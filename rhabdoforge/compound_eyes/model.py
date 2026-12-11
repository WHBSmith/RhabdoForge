"""
The main user-facing CompoundEyeModel class that wraps the data buffers.
Does all the building, and exposes properties that the other views can re-expose.
"""
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union, Tuple, List
import numpy as np
from numpy.typing import ArrayLike

from rhabdoforge.types import WORLD_FORWARD, METADATA_BIT_LAYOUT, rhab_static_dtype, rhab_dynamic_dtype
from rhabdoforge.utils import norm_l2, broadcast_to_shape, broadcast_1d, resolve_path

from rhabdoforge.engine.meshes import icosphere, fibonacci_sphere
from rhabdoforge.geometry.ghosting import combine_clouds
from rhabdoforge.geometry.lattice import lattice_confidence
from rhabdoforge.geometry.circular import resultant
from rhabdoforge.geometry.hexatic import hexatic_axis_angle, hexatic_order
from rhabdoforge.geometry.linalg import tangent_frames, local_to_world, tangent_bearing
from rhabdoforge.geometry.neighbours import (
    knn, topological_spacing, metric_spacing, delaunay_neighbours, padded_neighbours, identify_boundary_points
)
from rhabdoforge.geometry.fields import smooth_phasors, smooth_field_partitioned
from rhabdoforge.geometry.spherical import (
    angle_to_chord, sphere_to_stereo, angular_separation, mean_extreme_separations
)

from rhabdoforge.compound_eyes.buffers import Buffer
from rhabdoforge.compound_eyes.rhabdomeres import RhabdomereBundle
from rhabdoforge.compound_eyes.helpers.neural_superposition import (
    wire_neural_superposition, get_conflict_masks, get_noconflict_masks, refine_chi
)
from rhabdoforge.compound_eyes.helpers.acceptance import (
    SnyderAcceptance, SamplingAcceptance, LensOptics, RhabdomereOptics, ExplicitAcceptance
)
from rhabdoforge.compound_eyes.helpers.waveguide import WaveguideAcceptance, solve_per_lens
from rhabdoforge.compound_eyes.helpers.alignment import BundlesAligner
from rhabdoforge.compound_eyes.helpers.spectral import RGB_NM
from rhabdoforge.compound_eyes.views import SpatialQueries, BaseView, OmmatidiumView, EyeView, RhabdomereView

# Fraction of the rhabdomere diameter the pupil mechanism removes at h = 0 (for non-waveguide models only)
PUPIL_MAX_CLOSURE = 0.5


if TYPE_CHECKING:
    from rhabdoforge.compound_eyes.helpers.acceptance import AcceptanceModel
    from rhabdoforge.compound_eyes.helpers.alignment import AlignmentResult


# TODO Should store the rotational alignment of the anisotropy to the lattice somewhere??

logger = logging.getLogger(__name__)


class Model(SpatialQueries, BaseView):
    """
    A (set of) compound eyes specified as N ommatidia positions / directions
    and a bundle of R rhabdomeres per ommatidium.
    """

    def __init__(self,
            directions: ArrayLike,
            positions: ArrayLike,
            bundle: Optional['RhabdomereBundle'] = None,
            eye_indices: Optional[ArrayLike] = None,
            aperture_um: Optional[Union[float, ArrayLike]] = None,
            interommatidial_angles_rad: Optional[ArrayLike] = None,
            acceptance: Optional['AcceptanceModel'] = None,
            bundle_orientations: Optional[ArrayLike] = None,
            chiralities: Optional[ArrayLike] = None,
            orientation: Optional['BundlesAligner'] = None,
            flow_direction: Optional[ArrayLike] = None,
            lens_packing: float = 0.9,
        ):

        print('Building compound eye model...')

        self._spatial = {}

        # ============ Validate shapes ============

        pos = np.asarray(positions).reshape(-1, 3)
        fwd = np.asarray(directions).reshape(-1, 3)

        if fwd.shape != pos.shape:
            raise ValueError('Directions and Positions must have the same shape.')

        N = fwd.shape[0]
        if N == 0:
            raise ValueError('CompoundEyeModel needs at least 1 ommatidium')
        self._N = N

        # ============ Rhabdomere bundle ============

        if bundle is not None:
            self._bundle = bundle
        else:
            self._bundle = RhabdomereBundle()  # default R=1
        self._R = self._bundle.count

        # 1 slot per bound LP mode (also defines MAX_LP_MODES in shader)
        if isinstance(acceptance, WaveguideAcceptance):
            self._max_modes = max(int(self._rhab_optics().nb_modes.max()), 1)
        else:
            self._max_modes = 1

        # ============ All sizes now known -> allocate the buffer ============

        self._buf = Buffer(shape=(self._N, self._R),
                           rhab_static_dtype=rhab_static_dtype(self._max_modes),
                           rhab_dynamic_dtype=rhab_dynamic_dtype(self._max_modes))

        # ============ Apply geometry ============

        self._buf['position'] = pos
        self._buf['forward'] = norm_l2(fwd).astype(np.float32)
        self._buf['right'], self._buf['up'] = tangent_frames(self._buf['forward'])

        # ============ Fill bundle-originating stuff ============

        self._buf['move_duration'] = self._bundle.move_duration
        self._buf['return_duration'] = self._bundle.return_duration
        self._buf['tau_adapt_fast'] = self._bundle.tau_fast
        self._buf['tau_adapt_slow'] = self._bundle.tau_adapt
        self._buf['tau_pupil'] = self._bundle.tau_pupil
        self._buf['tau_return'] = self._bundle.tau_return
        self._buf['ampl_lateral'] = self._bundle.ampl_lat_um
        self._buf['ampl_axial'] = self._bundle.ampl_ax_um
        self._buf['sensitivity'] = self._bundle.sensitivity
        self._buf['tau_membrane'] = self._bundle.tau_membrane
        self._buf['diameter_um'] = self._bundle.diameters_um
        self._buf['wavelength_um'] = self._bundle.wavelengths_nm * 1e-3

        # ============ First need to know Eye membership ============

        self._spatial_version = 0

        if eye_indices is not None:
            arr = np.asarray(eye_indices, dtype=np.uint32).reshape(-1)

            _, eye_id_bits = METADATA_BIT_LAYOUT['eye_id']
            max_eyes = self._buf.max_value('eye_id')

            if arr.size != self._N:
                raise ValueError(f'eye_indices size {arr.size} must equal N={self._N}')
            if int(arr.max()) >= max_eyes + 1:
                raise ValueError(f'eye_indices exceed {max_eyes} ({eye_id_bits}-bit field)')

            eye_membership = eye_indices
        else:
            eye_membership = self._identify_distinct_eyes()

        self._buf['eye_id'] = eye_membership

        self._apply_canonical_order()

        self._eyes = self._instantiate_eyes()

        # ============ Ommatidia lattice properties ============

        # Fraction spacing that the lens diameter occupies: 1.0 = fully touching, 0.9 leaves a small interommatidial cuticle gap, etc
        self._lens_packing: float = float(max(0.0, lens_packing))

        # Build IOA / tilt / order / is_edge / trust, and the spacing used for apertures
        ioa_spacing = self._compute_lattice_properties(ioa_override=interommatidial_angles_rad)

        # ============ Lens diameters (apertures) ============

        if aperture_um is not None:
            facet_apertures = broadcast_1d(aperture_um, self._N, 'aperture_um')
        else:
            facet_apertures = self._estimate_apertures(ioa_spacing)

        med_ap = np.median(facet_apertures)
        if not (0.5 < med_ap < 500.0):
            logger.warning(
                f'Median lens aperture is {med_ap:.3g} µm, which is outside any plausible '
                f'range for a compound eye. Eye units are micrometres, check the scale '
                f'of the positions you passed (eye_radius / scaffold units).'
            )

        self._buf['aperture_um'] = facet_apertures

        # ============ Focal length ============

        # It scales with aperture (larger facets -> focus longer -> narrower RFs)
        #
        # Note: this feeds both the Snyder acceptance model and the microsaccade lever arm,
        # so it is computed whenever focal_um is available, no matter which acceptance model is used

        if self._bundle.focal_um is not None:

            # The bundle's focal length comes from its reference lens ref_aperture_um (or the median lens)
            # then all lenses get this F-number
            self._ref_aperture_um = self._bundle.ref_aperture_um or float(np.median(self._buf['aperture_um']))
            f_per_lens = self.f_number * self._buf['aperture_um']

            # Prevent absurdly small/zero focal lengths on degenerate edge lenses
            focal_um = np.where(f_per_lens > 1e-3, f_per_lens, self._bundle.focal_um)
        else:
            # Fallback: Assume diurnal apposition eye with F-number ~= 2.0,  f = D * F#
            logger.debug('Rhabdomere bundle focal_um is None. Assuming F-number = 2.0 for fallback focal lengths.')
            self._ref_aperture_um = None
            focal_um = self._buf['aperture_um'] * 2.0

        self._buf['focal_um'] = focal_um

        # ============ Rhabdomere bundle orientation ============

        use_aligner = (orientation is not None) or (flow_direction is not None) or (self._R > 1)

        if bundle_orientations is not None and chiralities is not None:
            result = BundlesAligner.explicit_alignment(self, bundle_orientations, chiralities)

        elif use_aligner:
            if orientation is not None:
                aligner = orientation
            elif flow_direction is not None:
                aligner = BundlesAligner(flow_direction)
            else:
                aligner = BundlesAligner(-WORLD_FORWARD)

            result = aligner.compute(self, override_chi=bundle_orientations, override_chirality=chiralities)

        else:
            result = BundlesAligner.trivial_alignment(self._N)

            result.saccade_phasor = self._buf['up'].copy()
            # result.saccade_phasor = self._buf['right'].copy()  # debug thing

        self._bundle_orientation_backwrite(result)

        # ============ Acceptance angles ============

        if acceptance is not None:
            self._acceptance_model = acceptance
        else:
            self._acceptance_model = SnyderAcceptance() if self._bundle.focal_um is not None else SamplingAcceptance()

        acceptance_angles = self._compute_acceptance(self._acceptance_model)

        self._buf['rest_acc_angles'] = acceptance_angles
        self._buf['curr_acc_angles'] = acceptance_angles

        self._channel_nm = np.asarray(RGB_NM, dtype=np.float64)
        self._compute_pupil_response()
        self._compute_axial_response()
        self._bake_modes()

        self._buf['curr_mode_weight'] = self._buf['mode_weight'].reshape(self._N, self._R, self._max_modes).copy()

        # ============ Fill other ommatidia neighbourhood related stuff ============

        self._buf['omm_id'] = self.omm_indices

        # Rhabdomere type within the bundle
        max_rhab_R = self._buf.max_value('rhab_R')
        if self._R > max_rhab_R + 1:
            logger.warning(
                f"Bundle has {self._R} rhabdomeres but 'rhab_R' is {METADATA_BIT_LAYOUT['rhab_R'][1]} bits "
                f"(max index {max_rhab_R}). Types above R{max_rhab_R + 1} will wrap around."
            )
        self._buf['rhab_R'] = np.broadcast_to(np.arange(self._R, dtype=np.uint32), (self._N, self._R))

        # First-ring neighbour count per ommatidium (Gabriel graph degree)
        neighbour_count = np.zeros(self._N, dtype=np.uint32)
        for eye in self._eyes:
            neighbour_count[eye.indices] = eye._get_first_ring_graph()['degree']

        self._buf['neighbour_count'] = neighbour_count
        self._buf['is_binocular'] = self._identify_binocular_ommatidia()

        # ============ Neural superposition ============
        self._wiring_trace = None

        if self._bundle.has_superposition:
            wire_neural_superposition(self, apply=True)
            # Note: self._conflicts_cache is initialised with apply=True,
            #  but it must be set to None by any thing that changes the bundles orientation

        else:
            # No superposition: each receptor is its own source
            self._buf['cartridge_src'] = np.arange(self.size, dtype=np.uint32).reshape(self._N, self._R)
            self._buf['is_wired'] = True

            self._superposition_wired = False
            self._conflicts_cache = get_noconflict_masks(self._N, self._R)

        print('Done building compound eye model.')

    @classmethod
    def from_sphere(cls,
            n: int = 2000,
            eye_radius: float = 200.0,
            method: str = 'icosphere',
            force_isotropic: bool = False,
            separation: Optional[float] = 100.0,
            midline_eps: float = 1e-9,
            **kwargs,
        ) -> 'Model':
        """
        Construct a spherical compound eye.

        Args:
            - n: int, Approximate number of ommatidia.
            - eye_radius: float, Sphere radius in micrometers (default 200 µm).
            - method: {'icosphere', 'fibonacci'}, Spherical sampling method.
            - separation: float, optional. Lateral gap between the two hemispheres in micrometers (default 100 µm).
                None or <= 0 disables the split and generates a full sphere.
                >= 0 separates the sphere in two eyes and translates each half outward along x by separation/2.
            - **kwargs: Forwarded to __init__.
        """

        method = str(method).lower()
        dirs = icosphere(n) if 'ico' in method else fibonacci_sphere(n) if 'fibo' in method else None

        if dirs is None:
            raise ValueError("Method must be 'icosphere' or 'fibonacci'")

        split_eyes = separation is not None and separation >= 0.0

        if split_eyes:
            # Drop the row exactly on the split
            on_midline = np.abs(dirs[:, 0]) <= midline_eps
            if on_midline.any():
                logger.debug(f'from_sphere: dropped {int(on_midline.sum())} lens(es) on the sagittal plane')
                dirs = dirs[~on_midline]

        if force_isotropic:
            # Theoretical IOA for N facets (lenses) tiled hexagonally on a sphere
            n_actual = len(dirs)
            kwargs['interommatidial_angles_rad'] = [np.sqrt((4.0 * np.pi) / (n_actual * np.sqrt(3.0) / 2.0))] * 2

        positions = (dirs * float(eye_radius)).astype(np.float32)

        if split_eyes:
            right = dirs[:, 0] > 0.0  # strict: nothing sits on the plane any more
            kwargs['eye_indices'] = right.astype(np.uint32)  # 0 = left (-x), 1 = right (+x)

            shift = 0.5 * float(separation)
            positions[right, 0] += shift
            positions[~right, 0] -= shift

        return cls(directions=dirs, positions=positions, **kwargs)

    @classmethod
    def from_lenses(cls,
            directions: ArrayLike,
            positions: ArrayLike,
            **kwargs,
        ) -> 'Model':
        """
        Explicit facet (lens) placement. Forwards to __init__.
        """
        return cls(directions=directions, positions=positions, **kwargs)

    @classmethod
    def from_file(cls, path: Path | str, **kwargs) -> 'Model':
        """
        Load a species model from a .npz archive of raw geometry.

        This is a geometry-level loader: it reads lens positions and
        directions (plus a few optional fields) and re-runs the full
        construction pipeline.

        To save/load an already-built model (post-orientation, post-wiring),
        use Buffer.to_file() / Buffer.from_file().

        Required fields (any of these names accepted, in order of preference):
            - positions: (N, 3), lens world positions
                aliases: 'positions', 'pos', 'ommatidia_positions', 'lens_positions'
            - directions: (N, 3), lens optical axes
                aliases: 'directions', 'dirs', 'ommatidia_directions', 'lens_directions', 'forward'

        Optional fields (used when present, otherwise defaults apply):
            - eye_indices: 'eye_indices', 'eye_ids', 'eye_id', 'eye_idx', 'eye_index'
            - left / right: (N,) bool, fallback if no eye_indices
            - aperture_um: 'lens_aperture_um', 'lens_diameter', 'aperture_um'
            - interommatidial_angles_rad: 'interommatidial_angles_rad', 'ioa', 'ioa_angles', 'ioa_axes'
            - acceptance (rest angles Δρ, FWHM): 'acceptance_angles', 'acceptance', 'rho'
            - bundle_orientations: 'bundle_orientations', 'chi'
            - chiralities: 'chiralities', 'chirality'

        Any keyword argument forwarded explicitly via **kwargs overrides what's found in the file.
        """

        path = resolve_path(path)
        with np.load(path, allow_pickle=False) as data:
            available = [s.lower() for s in data.files]

            def fp(candidates):
                for name in candidates:
                    if name in available:
                        return np.asarray(data[name])
                return None

            positions = fp(['positions', 'pos', 'ommatidia_positions', 'lens_positions'])
            directions = fp(['directions', 'dirs', 'ommatidia_directions', 'lens_directions', 'forward'])

            if positions is None or directions is None:
                raise ValueError(
                    f"{path.name}: required 'positions' and 'directions' not found. "
                    f"Available keys: {available}"
                )

            # Resolve eye ids: explicit field, else infer from is_left / is_right.
            # If neither is present, falls back to island detection, and auto-assign sides from centroid x.
            if 'eye_indices' not in kwargs:
                eye_indices = fp(['eye_idx', 'eye_ids', 'eye_id', 'eye_index'])

                if eye_indices is None:
                    is_left = fp(['l', 'left', 'is_left'])
                    is_right = fp(['r', 'right', 'is_right'])

                    if is_left is not None:
                        # Convention: 0 = left, 1 = right
                        eye_indices = (~is_left.astype(bool)).astype(np.uint32)
                    elif is_right is not None:
                        eye_indices = is_right.astype(np.uint32)

                if eye_indices is not None:
                    kwargs['eye_indices'] = eye_indices

            aliases = {
                'aperture_um': ['lens_aperture_um', 'lens_aperture', 'lens_diameter_um', 'lens_diameter', 'aperture_um'],
                'interommatidial_angles_rad': ['interommatidial_angles_rad', 'interommatidial_angles', 'ioa', 'ioa_angles', 'ioa_axes'],
                'bundle_orientations': ['bundle_orientations', 'chi'],
                'chiralities': ['chiralities', 'chirality']
            }
            for param, al in aliases.items():
                if param not in kwargs and (v := fp(al)) is not None:
                    kwargs[param] = v

            if 'acceptance' not in kwargs and (rho := fp(['acceptance_angles_rad', 'acceptance_angles', 'acceptance', 'rho'])) is not None:
                kwargs['acceptance'] = ExplicitAcceptance(rho)

        logger.info(f"Loaded {positions.shape[0]} ommatidia from {path}")

        return cls(directions=directions, positions=positions, **kwargs)

    # Some basic properties

    def __repr__(self) -> str:
        return (
            f"CompoundEyeModel(N={self.shape[0]}, R={self.shape[1]}, "
            f"eyes={len(self._eyes)}, bundle={self._bundle.name!r})"
        )

    def __getitem__(self, key):
        return OmmatidiumView(self, self.omm_indices[key])

    @property
    def model(self) -> 'Model':
        return self

    @property
    def buffer(self) -> 'Buffer':
        return self._buf

    @property
    def omm_indices(self) -> np.ndarray:
        return np.arange(self._N, dtype=np.intp)

    @property
    def indices(self) -> np.ndarray:
        """Alias for omm_indices, allowing Model to duck-type as a view."""
        return self.omm_indices

    @property
    def rhab_indices(self) -> np.ndarray:
        return np.arange(self._N * self._R, dtype=np.intp)

    @property
    def rhabdomeres(self) -> 'RhabdomereView':
        return RhabdomereView(self, self.rhab_indices)

    @property
    def ommatidia(self) -> 'OmmatidiumView':
        return OmmatidiumView(self, self.omm_indices)

    # Private - Data management helpers

    def _bump_spatial_ver(self) -> None:
        self._spatial_version += 1

    def _apply_canonical_order(self) -> None:
        """
        Permute all buffers in place into a deterministic canonical order.

        Sorted by eye, then a serpentine latitude raster within each eye.
        Stable lexsort + using original index as tiebreaker -> identical inputs give bitwise-identical order

        Bands are anchored at the projected eye centre (function of the eye's mean direction), so
        only ommatidia within ~1 spacing of a band edge can move in the ordering (and they move by at most ~1 row)
        """

        eye_id = np.asarray(self._buf['eye_id']).reshape(self._N, self._R)[:, 0]
        directions = np.asarray(self._buf['forward']).reshape(self._N, 3)

        blocks = []
        for e in np.unique(eye_id):
            loc = np.flatnonzero(eye_id == e)  # Global indices, ascending
            if loc.size <= 2:
                blocks.append(loc)
                continue

            # Stereographic projection about the eye's mean direction
            pts2d, *_ = sphere_to_stereo(directions[loc])
            py = pts2d[:, 1]

            # Band width ~1 ommatidial spacing (median nearest-neighbour gap)
            w = np.nanmedian(metric_spacing(query_points=pts2d, k=1))
            if not np.isfinite(w) or w <= 0.0:
                w = 1.0

            band  = np.floor(py / w).astype(np.int64)  # latitude bands anchored at 0
            sweep = np.where(band % 2 == 0, pts2d[:, 0], -pts2d[:, 0])  # serpent: alternate sweep

            order = np.lexsort((loc, sweep, band))  # band > sweep > original idx
            blocks.append(loc[order])

        self._buf.reorder(np.concatenate(blocks).astype(np.intp))

    # Private - Rhabdomere bundle orientation backwrite

    def _bundle_orientation_backwrite(self, orientation: 'AlignmentResult') -> None:
        """
        Backwrite an OrientationResult into the corresponding data fields.
        Called by 'BundlesAligner.apply()' and during construction.
        """

        chi = orientation.chi.astype(np.float32)
        chirality = orientation.chirality.astype(np.float32)

        sacc = orientation.saccade_phasor.astype(np.float32)

        sx = np.einsum('ij,ij->i', sacc, self._buf['right'])
        sy = np.einsum('ij,ij->i', sacc, self._buf['up'])
        mag = np.hypot(sx, sy).clip(min=1e-8)

        self._buf['saccade_dxdy'][:, 0] = sx / mag
        self._buf['saccade_dxdy'][:, 1] = sy / mag

        # Write per-rhabdomere data

        rot_dx, rot_dy = self._bundle.rotated_offsets(chi, chirality)
        self._buf['rest_offset'] = np.stack([rot_dx, rot_dy], axis=-1).astype(np.float32)

        if self._R == 1:
            # Simple model (R=1): chi follows the hexagonal lattice tiling
            self._buf['chi'] = self._buf['ioa_tilt'].copy()
        else:
            # Full model: actual rhabdomere bundle orientation
            self._buf['chi'] = chi

        self._buf['chirality_neg'] = (chirality < 0).astype(np.uint32)

        # Rhabdomeres rest directions: unit vector from the positioned rhabdomere tip through the lens nodal point
        nodal_dist = self._bundle.focal_um or np.median(self._buf['focal_um'])

        tip_local = np.stack([rot_dx, rot_dy, np.full(self.shape, -nodal_dist, dtype=np.float32)], axis=-1)
        tip_world = local_to_world(tip_local, self._buf['right'], self._buf['up'], self._buf['forward'])

        # Initialise the actuated direction
        self._buf['curr_direction'] = norm_l2(-tip_world).astype(np.float32)

        self._conflicts_cache = None

    # Private - Derived properties assignment

    def _identify_binocular_ommatidia(self, angle_threshold: Optional[float] = None, degrees: bool = True) -> np.ndarray:
        """
        Identifies ommatidia: overlapping visual fields with contralateral eyes.
        """
        is_binocular = np.zeros(self._N, dtype=bool)

        for eye in self.eyes:
            other = np.setdiff1d(self.omm_indices, eye.indices) # all ommatidia *not* in this eye

            if other.size == 0:
                continue

            # If threshold not provided use 1.1 local IOA
            if angle_threshold is None:
                thresh_rad = np.mean(self._buf['ioa_angles'][eye.indices, 1]) * 1.1
            else:
                thresh_rad = np.deg2rad(angle_threshold) if degrees else angle_threshold

            other_view = OmmatidiumView(self, other)
            _, dist = other_view.query_directions(eye.directions, k=1)
            is_binocular[eye.indices] = dist[:, 0] <= angle_to_chord(thresh_rad)

        return is_binocular

    # Private - Facets (lenses) lattice geometry helpers
    #
    # TODO: This is now a lot of logic for lattice properties, should probably move to a file in helpers submodule

    def _lattice_props_pass1(self, k_search: int = 12) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        First pass (before is_edge/IOA exist).

        Per-ommatidium lattice properties from the local first-ring neighbour graph.

        Computes three things:

        - IOA (minor, major): angular separations in optical axis space.
            Sorted over first-ring neighbours.
            minor = mean of the 2 smallest,
            major = mean of the 2 largest
        - Tilt: lattice rotation in the ommatidium's tangent frame, computed via the hexatic order
              Ψ6 over first-ring neighbour bearings.
              Magnitude of Ψ6: 1.0 = perfect hex, 0.0 = isotropic disorder
        - Spacing: median first-ring distance in world units

        Args:
            - k_search: number of neighbours to query per ommatidium (~ a few rings).

        Returns:
            ioa_angles: (N, 2) (minor, major) in radians
            ioa_tilts: (N,) lattice tilt in radians, in [-π/6, +π/6]
            spacing: (N,) median first-ring distance, world units

        Note: receptors get a separate per-receptor 'acc_tilt' written by the orientation pipeline (chi).
        The ioa_tilt here is the lattice's own rotation, the orientation pipeline does not overwrite this.
        """

        ioa_minor = np.zeros(self._N, dtype=np.float32)
        ioa_major = np.zeros(self._N, dtype=np.float32)
        ioa_tilts = np.zeros(self._N, dtype=np.float32)
        ioa_order = np.zeros(self._N, dtype=np.float32)
        spacing = np.zeros(self._N, dtype=np.float32)

        for eye in self._eyes:
            n = len(eye)
            if n < 2:
                continue

            indices = eye.indices

            neighbours = eye.neighbours(query=indices, k=k_search, immediate_only=False)
            if not neighbours:
                continue

            neighb_indices = neighbours.indices

            positions = self._buf['position', indices]
            directions = self._buf['forward', indices]
            rights = self._buf['right', indices]
            ups = self._buf['up', indices]

            neighb_dirs = self._buf['forward', neighb_indices]
            neighb_pos = self._buf['position', neighb_indices]
            is_immediate = neighbours.immediate

            # Optical IOA: angular separation in optical-axis space
            angular_sep = angular_separation(directions[:, None, :], neighb_dirs)
            bearings = tangent_bearing(neighb_pos, positions, rights, ups)

            # Hexatic order over the first ring
            z_avg = resultant(angles=bearings, weights=is_immediate, axis=1, fold=6)

            e_tilts = hexatic_axis_angle(z_avg)
            e_psi6_mag = hexatic_order(z_avg)

            # IOA: mean of 2 smallest / 2 largest first ring separations
            e_minor, e_major = mean_extreme_separations(angular_sep, is_immediate)

            # Neighbourhood too sparse: fallback to simple mean over whatever is immediate, zero if nothing
            if np.any(sparse_mask := is_immediate.sum(axis=1) < 2):

                with np.errstate(all='ignore'):
                    fallback = np.nanmean(np.where(is_immediate, angular_sep, np.nan), axis=1)

                fallback = np.where(np.isfinite(fallback), fallback, 0.0)

                e_minor = np.where(sparse_mask, fallback, e_minor)
                e_major = np.where(sparse_mask, fallback, e_major)
                e_tilts = np.where(sparse_mask, 0.0, e_tilts)

            # Ommatidia spacing
            adj = eye._get_first_ring_graph()['adjacency']
            e_spacing = topological_spacing(points=positions, neighbours=adj, reduce=np.median)

            # Smooth lattice axis as a 6-fold phasor
            g2l = np.full(self._N, -1, dtype=np.intp)
            g2l[indices] = np.arange(n)

            e_tilts_z6_smoothed = smooth_phasors(
                values=np.exp(6j * np.asarray(e_tilts, dtype=np.float64)),
                neighbours=np.where(is_immediate, g2l[neighb_indices], -1),
                weights=e_psi6_mag,
                n_iter=2
            )
            e_tilts = hexatic_axis_angle(e_tilts_z6_smoothed)  # put angles back in (-pi/6, pi/6]

            ioa_minor[indices] = np.where(np.isfinite(e_minor), e_minor, 0.0)
            ioa_major[indices] = np.where(np.isfinite(e_major), e_major, 0.0)
            ioa_tilts[indices] = e_tilts
            ioa_order[indices] = e_psi6_mag
            spacing[indices] = e_spacing

        ioa_angles = np.stack([ioa_minor, ioa_major], axis=-1)

        return ioa_angles.astype(np.float32), ioa_tilts.astype(np.float32), ioa_order.astype(np.float32), spacing.astype(np.float32)

    def _lattice_props_pass2(self):
        """
        Second pass (for once is_edge/IOA exist).

        Closes each boundary ring with the ghosts and re-measures IOA / tilt / |Psi6| / spacing
        over the closed ring, blending each into the provisional field by trust
        (so interior is almost untouched, and boundary is taken from the closed ring)
        """

        minor = self.interommatidial_angles[:, 0].copy()
        major = self.interommatidial_angles[:, 1].copy()

        tilt = self.interommatidial_tilt.copy()
        h_order = self._hexatic_order.copy()

        spacing = np.zeros(self._N, dtype=np.float32)

        for eye in self._eyes:
            n = len(eye)

            indices = eye.indices
            adj = eye._get_first_ring_graph()['adjacency']
            positions = self._buf['position', indices]

            if n < 3:
                if n >= 2:
                    spacing[indices] = topological_spacing(positions, adj, reduce=np.median)
                continue

            directions = self._buf['forward', indices]
            rights = self._buf['right', indices]
            ups = self._buf['up', indices]

            g_pos, g_dirs = eye.ghost_positions, eye.ghost_directions

            combined_pos, combined_dirs, _ = combine_clouds(
                real_pos=positions, ghost_pos=g_pos,
                real_dirs=directions, ghost_dirs=g_dirs
            )

            # Exact topological first ring on the sphere
            neighb_ragged = delaunay_neighbours(combined_dirs, max_length_factor=1.8)

            # Take just the real points' queries, pad them, and get the valid topological mask
            neighbours, valid_neighbours = padded_neighbours(neighbours=neighb_ragged[:n], masked=True)

            neighb_dirs = combined_dirs[neighbours]
            neighb_pos = combined_pos[neighbours]

            # Optical IOA: angular separation in optical-axis space
            angular_sep = angular_separation(directions[:, None, :], neighb_dirs)

            # Hexatic order over the first ring
            bearings = tangent_bearing(neighb_pos, positions, rights, ups)
            z = resultant(angles=bearings, weights=valid_neighbours, axis=1, fold=6)

            e_tilt = hexatic_axis_angle(z)
            e_order = hexatic_order(z)

            # IOA: mean of 2 smallest / 2 largest first ring separations
            e_minor, e_major = mean_extreme_separations(angular_sep, valid_neighbours)
            e_minor = np.where(np.isfinite(e_minor), e_minor, minor[indices])
            e_major = np.where(np.isfinite(e_major), e_major, e_minor)

            # Smooth the refined tilt over the real first ring
            e_tilt = hexatic_axis_angle(
                smooth_phasors(values=np.exp(6j * e_tilt), neighbours=adj, weights=e_order, n_iter=2)
            )

            # Closed-ring spacing from the same topological neighbours as the IOA/hexatic fields above
            nb_dist = np.linalg.norm(neighb_pos - positions[:, None, :], axis=-1)
            with np.errstate(all='ignore'):
                s_ghost = np.nanmedian(np.where(valid_neighbours, nb_dist, np.nan), axis=1)
            s_graph = topological_spacing(points=positions, neighbours=adj, reduce=np.median)

            c = self._trust[indices]  # 1 = trust provisional, 0 = take refined
            cz = c.astype(np.float64)

            minor[indices] = (c * minor[indices] + (1.0 - c) * e_minor)
            major[indices] = (c * major[indices] + (1.0 - c) * e_major)
            h_order[indices] = (c * h_order[indices] + (1.0 - c) * e_order)

            # Tilt blends as a 6-fold phasor
            z_blend = cz * np.exp(6j * tilt[indices]) + (1.0 - cz) * np.exp(6j * e_tilt)
            tilt[indices] = hexatic_axis_angle(z_blend)

            s = c * s_graph + (1.0 - c) * s_ghost
            bad = ~(np.isfinite(s) & (s > 0))
            s[bad] = s_ghost[bad]
            spacing[indices] = s

        ioa_angles = np.stack([minor, major], axis=-1)

        return ioa_angles.astype(np.float32), tilt.astype(np.float32), h_order.astype(np.float32), spacing.astype(np.float32)

    def _compute_lattice_properties(self, ioa_override: Optional[ArrayLike] = None, n_rings: int = 1) -> np.ndarray:
        """
        Build every first-ring lattice property

            1. provisional IOA / tilt / order   (_lattice_props_pass1, no ghosts)
            2. edge classification              (_identify_edge_ommatidia)
            3. trust field                      (_lattice_trust_field)
            4. ghost-refined IOA / tilt / order / spacing, blended by trust (_lattice_props_pass2)

        Writes ioa_angles, ioa_tilt, _hexatic_order, is_edge and _trust,
        and returns the (N,) spacing that feeds aperture estimation

        Args:
            ioa_override: optional user-supplied IOA. Ghosts still use it,
                but the refined IOA is not written back over it.
        """
        ioa_prov, tilt_prov, order_prov, _ = self._lattice_props_pass1()

        self._hexatic_order = order_prov

        if ioa_override is not None:
            ioa_prov = broadcast_to_shape(
                ioa_override, shape=(self._N, 2),
                accepted=[((2,), (1,)), ((self._N, 2), (0, 1))],
                name='interommatidial_angles_rad',
            )

        self._buf['ioa_angles'] = ioa_prov
        self._buf['ioa_tilt'] = tilt_prov

        is_edge = np.zeros(self._N, dtype=bool)
        trust = np.zeros(self._N, dtype=np.float32)

        for eye in self._eyes:
            indices = eye.indices

            if len(eye) < 3:
                is_edge[indices] = True
                continue

            graph = eye._get_first_ring_graph()

            if n_rings <= 1:
                is_edge[indices] = graph['is_boundary']
            else:
                # Only propagate if requested
                is_edge[indices] = identify_boundary_points(
                    points2d=graph['points2d'],
                    neighbours=graph['adjacency'],
                    simplices=graph['simplices'],       # only if method = 'alpha'
                    method='gap',
                    n_rings=n_rings
                )

            trust[indices] = lattice_confidence(
                hex_order=self._hexatic_order[indices],
                is_boundary=self._buf['is_edge', indices]
            )

        self._buf['is_edge'] = is_edge
        self._trust = trust

        # Refined pass uses the closed boundary rings (ghosts)
        r_ioa, r_tilt, r_order, spacing = self._lattice_props_pass2()

        if ioa_override is None:
            self._buf['ioa_angles'] = r_ioa
            self._buf['ioa_tilt'] = r_tilt
            self._hexatic_order = r_order

        for eye in self._eyes:
            if len(eye) > 0:
                logger.debug(
                    f"Eye {eye.eye_index} lattice |Ψ6|: {float(np.mean(self._hexatic_order[eye.indices])):.3f}, "
                    f"median spacing: {float(np.median(spacing[eye.indices])):.3f}"
                )

        return spacing

    def _estimate_apertures(self,
            ioa_spacing: np.ndarray,
            fallback_aperture: float = 20.0
        ) -> np.ndarray:
        """
        Estimate per-lens aperture (diameter, μm) from 3D first-ring spacing.
        """

        # Base fallback from median spacing
        diameters = (self._lens_packing * ioa_spacing).astype(np.float32)
        valid_diameters = diameters[diameters > 0]
        fallback_val = np.median(valid_diameters) if valid_diameters.size > 0 else fallback_aperture
        diameters = np.where(diameters > 0, diameters, fallback_val)

        for eye in self._eyes:
            n = len(eye)
            if n < 3:
                continue

            indices = eye.indices
            graph = eye._get_first_ring_graph()
            pts3d = self._buf['position', indices]

            spacing = topological_spacing(pts3d, graph['adjacency'], reduce=np.median)

            mask_has_spacing = np.isfinite(spacing) & (spacing > 0)
            calc_diameters = self._lens_packing * spacing[mask_has_spacing]

            # Apply only to interior points (boundary points just keep their ioa_spacing estimate)
            update_mask = mask_has_spacing & eye.is_interior

            # Map local 'update_mask' back to global 'indices'
            diameters[indices[update_mask]] = calc_diameters[update_mask[mask_has_spacing]]

        # Denoise
        return self._smooth_aperture_field(diameters, k=6, n_iter=2, method='median', metric='angular')

    def _smooth_aperture_field(
        self,
        values: np.ndarray,
        k: int = 6,
        n_iter: int = 2,
        mask: Optional[np.ndarray] = None,
        method: str = 'mean',
        metric: str = 'angular',
    ) -> np.ndarray:
        """
        Smooth the per-lens diameter (aperture) scalar field (independently within each eye).
        (reuses each eye's cached KD-trees).
        """

        if n_iter <= 0:
            return values

        out = np.asarray(values).copy()

        g, n = [], []
        for eye in self._eyes:
            if len(eye) < 3:
                continue

            indices = eye.indices

            if metric == 'angular':
                _, neighb_indices = knn(
                    eye._get_tree('direction'),
                    self._buf['forward', indices],
                    k
                )
            else:
                neighb_graph = eye._get_neighbour_graph(k)
                neighb_indices = neighb_graph['neighbour_indices']

            g.append(indices)
            n.append(neighb_indices)

        return smooth_field_partitioned(
            values=out,
            neighbours=n,
            kind='scalar',
            groups=g,
            mask=mask,
            method=method,
            n_iter=n_iter,
        ).astype(np.float32)

    # Private - Neural superposition cache helper

    @property
    def _get_conflicts(self):
        """Recompute (and cache) the conflict / completeness masks."""
        if self._conflicts_cache is None:
            if self._superposition_wired:
                self._conflicts_cache = get_conflict_masks(self.cartridge_map, self._bundle.peripheral_indices)
            else:
                self._conflicts_cache = get_noconflict_masks(self._N, self._R)

        return self._conflicts_cache


    # Private - Eye membership helpers (for construction)

    def _identify_distinct_eyes(self, k: int = 6, dist_factor: float = 2.5) -> np.ndarray:
        """
        Spatial connected-components clustering to detect eyes (as spatially separated groups of ommatidia).

        Args:
            - dist_factor: factor multiplying the median distance between all ommatidia. Can be generous.
        Returns:
            Array of island indices, (N,) uint32
        """
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        dists, indices = knn(
            tree=None,      # will make a transient tree (since this runs before Eye objects exist)
            query_points=self._buf['position'],
            k=k
        )

        median_edge = np.median(dists)
        if median_edge <= 0.0:
            # Degenerate: all points coincide, return a single island
            return np.zeros(self._N, dtype=np.uint32)

        keep = dists < (dist_factor * median_edge)
        rows = np.repeat(self.omm_indices, indices.shape[1])[keep.ravel()]
        cols = indices.ravel()[keep.ravel()]
        data = np.ones(keep.sum(), dtype=np.int8)

        neighbours_matrix = csr_matrix((data, (rows, cols)), shape=(self._N, self._N))
        _, labels = connected_components(neighbours_matrix, directed=False, return_labels=True)

        labels_uniq = np.unique(labels)
        nb_eyes = len(labels_uniq)

        max_eyes = self._buf.max_value('eye_id')
        if nb_eyes > max_eyes:
            raise ValueError(f'Detected {nb_eyes} eyes but the metadata field supports at most {max_eyes}.')

        # Reorder: ascending centroid x
        centroids = np.stack([self._buf['position'][labels == e].mean(axis=0) for e in labels_uniq])
        order = np.lexsort((centroids[:, 2], centroids[:, 1], centroids[:, 0]))

        reordered = np.empty(nb_eyes, dtype=np.uint32)
        for new_id, raw_pos in enumerate(order):
            reordered[labels_uniq[raw_pos]] = np.uint32(new_id)

        return reordered

    def _instantiate_eyes(self, midline_buffer: float = 0.0) -> np.ndarray:
        """
        Instantiate Eye objects.

        Note: Each eye gets assigned a side ('left' / 'right' / 'midline').
        The side is decided by comparing the eye's centroid_x to an absolute
        world-coordinate threshold (midline_buffer).

        Args:
            - midline_buffer: Absolute threshold (in world position units) from the X=0 plane.
                Eyes whose centroid_x is within this distance are classified as 'midline' (e.g. ocelli).
        """

        eye_id = np.asarray(self._buf['eye_id']).reshape(self._N, self._R)[:, 0]
        nb_eyes = len(np.unique(eye_id))
        eye_instances = np.zeros(nb_eyes, dtype=object)

        for e in range(nb_eyes):
            omm_indices = np.flatnonzero(eye_id == e).astype(np.intp)
            centroid_x = self._buf['position'][omm_indices, 0].mean()

            if np.abs(centroid_x) <= midline_buffer:
                side = 'midline'
            elif centroid_x < 0.0:
                side = 'left'
            else:
                side = 'right'

            eye_instances[e] = EyeView(self, e, omm_indices, side=side)

        return eye_instances

    # Private - Acceptance angles helpers

    def _rhab_optics(self) -> RhabdomereOptics:
        return RhabdomereOptics(
            diameter_um=np.atleast_1d(self._bundle.diameters_um).astype(np.float32),
            wavelength_um=np.atleast_1d(self._bundle.wavelengths_nm).astype(np.float32) * 1e-3,
            n_rhabdomere=np.atleast_1d(self._bundle.n_rhabdomere).astype(np.float32),
            n_surround=np.atleast_1d(self._bundle.n_surround).astype(np.float32),
            defocus_um=self._bundle.tip_defocus_um,
            ref_focal_um=self._bundle.focal_um,
        )

    def _compute_acceptance(self, acceptance_model: 'AcceptanceModel') -> np.ndarray:

        lens_optics = LensOptics(
            focal_um=self._buf['focal_um'],
            aperture_um=self._buf['aperture_um'],
            ioa_minor=self._buf['ioa_angles'][:, 0],
            ioa_major=self._buf['ioa_angles'][:, 1]
        )

        acceptance_angles = acceptance_model(lens_optics, self._rhab_optics())
        if acceptance_angles.shape != (self._N, self._R, 2):
            raise ValueError(
                f'Acceptance model {type(acceptance_model).__name__} returned {acceptance_angles.shape}, expected {(self._N, self._R, 2)}')

        return acceptance_angles

    def set_channel_wavelengths(self, channel_nm: Optional[ArrayLike]) -> None:
        """
        Set the wavelengths (nm) corresponding to each of the (R, G, B) channel and re-bake the pupil transmittance.
        None: uses per-receptor peak wavelengths.
        """
        if channel_nm is not None:
            channel_nm = np.asarray(channel_nm, dtype=np.float64).reshape(-1)
            if channel_nm.size != 3:
                raise ValueError(f'channel_nm must have 3 values (R, G, B), got {channel_nm.size}')

        self._channel_nm = channel_nm
        self._compute_pupil_response()

    def _compute_pupil_response(self) -> None:
        """
        Bake in the effect of closing the pupil to distance h (um) for each rhabdomere
        (how much RF narrows and how much sensitivity decreases)

        Only used for waveguide acceptance models. Left at 1.0 otherwise (no effect).

        The RF narrowing is solved at each receptor's wavelength.
        The sensitivity drop is baked per (R, G, B) channel at the channel wavelengths.
        """
        self._buf['closed_pupil_ratio'] = 1.0
        self._buf['closed_pupil_transmit'] = 1.0

        if not isinstance(self._acceptance_model, WaveguideAcceptance):
            self._geometric_pupil_approx()
            return

        h = self._bundle.pupil_distance_um
        focal_um = np.clip(self._buf['focal_um'].astype(np.float64), 1e-6, None)
        f_number = focal_um / np.clip(self._buf['aperture_um'].astype(np.float64), 1e-6, None)

        optics = self._rhab_optics()

        ratio = np.ones((self._N, self._R), dtype=np.float32)
        transmit = np.ones((self._N, self._R, 3), dtype=np.float32)

        ch_lam_um = None if self._channel_nm is None else self._channel_nm * 1e-3

        for r in range(self._R):

            common = dict(
                f_number=f_number,
                focal_um=focal_um,
                v_number=float(optics.v_number[r]),
                diameter_um=float(optics.diameter_um[r]),
                wavelength_um=float(optics.wavelength_um[r]),
                defocus_um=optics.defocus_um,
                ref_focal_um=optics.ref_focal_um,
            )

            dark_hwhm = solve_per_lens('d_half', h_um=np.inf, **common)
            dark_peak = solve_per_lens('peak_power', h_um=np.inf, **common)
            lit_hwhm = solve_per_lens('d_half', h_um=h, **common)
            lit_peak = solve_per_lens('peak_power', h_um=h, **common)

            ratio[:, r] = lit_hwhm / dark_hwhm
            transmit[:, r, :] = (lit_peak / np.maximum(dark_peak, 1e-300))[:, None]

            if ch_lam_um is None:
                continue

            # V-number and phase term at each channel's wavelength
            for c in range(3):
                lam = float(ch_lam_um[c])
                ch = dict(common,
                          wavelength_um=lam,
                          v_number=float(np.pi * optics.diameter_um[r] / lam * optics.numerical_aperture[r]))

                ch_dark = solve_per_lens('peak_power', h_um=np.inf, **ch)
                ch_lit = solve_per_lens('peak_power', h_um=h, **ch)

                transmit[:, r, c] = ch_lit / np.maximum(ch_dark, 1e-300)

        self._buf['closed_pupil_ratio'] = ratio
        self._buf['closed_pupil_transmit'] = transmit

    def _lit_diameters(self) -> np.ndarray:
        """
        Effective rhabdomere diameters (R,) with the pupil closed for non-waveguide models.

        Heuristic for the pigment eating the field's outer edge:
            d_lit = d * (1 - PUPIL_MAX_CLOSURE * b / (b + h)), b = d / 2
            h = inf (dark): d_lit = d. h = 0: d_lit = d * (1 - PUPIL_MAX_CLOSURE)
        """

        d = np.broadcast_to(self._rhab_optics().diameter_um.astype(np.float64), (self._R,))
        h = self._bundle.pupil_distance_um

        if h is None or not np.isfinite(h):
            return d.copy()

        b = d / 2.0
        return d * (1.0 - PUPIL_MAX_CLOSURE * b / (b + max(h, 0.0)))

    def _geometric_pupil_approx(self) -> None:
        """
        Pupil for non-waveguide models: `pupil_distance_um` but read geometrically.

        - With a focal length (Snyder-like optics): the narrower rhabdomere shrinks the geometric blur term
        (the diffraction term is not changed) and sensitivity falls by the ratio of diffraction-spot energy
        (Gaussian, HWHM lambda/D) captured by the lit vs. dark aperture.
        - Without optics: just a linear shrink of the RF, sensitivity by area.
        """

        optics = self._rhab_optics()
        d = np.broadcast_to(optics.diameter_um.astype(np.float64), (self._R,))[None, :]

        d_lit = self._lit_diameters()[None, :]
        lam = np.broadcast_to(optics.wavelength_um.astype(np.float64), (self._R,))[None, :]

        if self._bundle.focal_um is None:
            ratio = np.broadcast_to(d_lit / d, (self._N, self._R))
            transmit = np.broadcast_to((d_lit / d)[..., None] ** 2, (self._N, self._R, 3))
        else:
            f = np.clip(self._buf['focal_um'].astype(np.float64), 1e-6, None)[:, None]
            D = np.clip(self._buf['aperture_um'].astype(np.float64), 1e-6, None)[:, None]

            def rho(diam):
                return np.hypot(np.arctan(diam / f), lam / D)

            ratio = rho(d_lit) / rho(d)

            lam_ch = lam[..., None] if self._channel_nm is None else (self._channel_nm * 1e-3)[None, None, :]
            sigma = lam_ch / D[..., None]   # (N, R, 3)

            def captured(diam):
                theta = np.arctan(diam / 2.0 / f)[..., None]
                return -np.expm1(-np.log(2.0) * (theta / sigma) ** 2)

            transmit = np.broadcast_to(captured(d_lit) / np.maximum(captured(d), 1e-300), (self._N, self._R, 3))

        self._buf['closed_pupil_ratio'] = ratio.astype(np.float32)
        self._buf['closed_pupil_transmit'] = transmit.astype(np.float32)

    def _bake_modes(self) -> None:
        """
        Bakes each mode's rest weight, pupil ratio and radians per HWHM.
        """

        M = self._max_modes

        rest_angle = self._buf['rest_acc_angles'].reshape(self._N, self._R, 2)[..., 0]

        mode_weight = np.zeros((self._N, self._R, M), dtype=np.float32)
        mode_weight[..., 0] = 1.0
        self._buf['mode_weight'] = mode_weight
        self._buf['mode_pupil_ratio'] = 1.0
        self._buf['rad_per_hwhm'] = 1.0
        self._buf['curr_mode_angle'] = np.repeat(rest_angle[..., None], M, axis=-1)

        if not isinstance(self._acceptance_model, WaveguideAcceptance):
            return

        h = self._bundle.pupil_distance_um
        focal_um = np.clip(self._buf['focal_um'].astype(np.float64), 1e-6, None)
        f_number = focal_um / np.clip(self._buf['aperture_um'].astype(np.float64), 1e-6, None)

        optics = self._rhab_optics()

        weight = np.zeros((self._N, self._R, M), dtype=np.float32)
        pupil_ratio = np.ones((self._N, self._R, M), dtype=np.float32)
        angle_ratio = np.ones((self._N, self._R, M), dtype=np.float32)
        rad_per_hwhm = np.ones((self._N, self._R), dtype=np.float32)

        for r in range(self._R):

            common = dict(
                f_number=f_number,
                focal_um=focal_um,
                v_number=float(optics.v_number[r]),
                diameter_um=float(optics.diameter_um[r]),
                wavelength_um=float(optics.wavelength_um[r]),
            )

            dark_hwhm = solve_per_lens('d_half', h_um=np.inf, defocus_um=optics.defocus_um, ref_focal_um=optics.ref_focal_um, **common)

            dark_peaks = np.stack([
                solve_per_lens('mode_peak', h_um=np.inf, defocus_um=optics.defocus_um, ref_focal_um=optics.ref_focal_um, mode=m, **common)
                for m in range(M)
            ], axis=-1)

            dark_hwhms = np.stack([
                solve_per_lens('mode_hwhm', h_um=np.inf, defocus_um=optics.defocus_um, ref_focal_um=optics.ref_focal_um, mode=m, **common)
                for m in range(M)
            ], axis=-1)

            weight[:, r, :] = dark_peaks / np.maximum(dark_peaks.sum(axis=-1, keepdims=True), 1e-300)
            angle_ratio[:, r, :] = dark_hwhms / dark_hwhm[..., None]
            rad_per_hwhm[:, r] = rest_angle[:, r] / np.maximum(dark_hwhm, 1e-300)

            if h is not None and np.isfinite(h):
                lit_peaks = np.stack([
                    solve_per_lens('mode_peak', h_um=h, defocus_um=optics.defocus_um, ref_focal_um=optics.ref_focal_um, mode=m, **common)
                    for m in range(M)
                ], axis=-1)
                pupil_ratio[:, r, :] = lit_peaks / np.maximum(dark_peaks, 1e-300)

        self._buf['mode_weight'] = weight
        self._buf['mode_pupil_ratio'] = pupil_ratio
        self._buf['rad_per_hwhm'] = rad_per_hwhm
        self._buf['curr_mode_angle'] = rest_angle[..., None] * angle_ratio

    def _compute_axial_response(self) -> None:
        """
        Bake in the effect of the axial microsaccade (how much the RF narrows at full drive),
        and the lateral offset at which the clipping term saturates.

        The axial move slides the rhabdomere tip along the optical axis. Waveguide models read
        that as a change of defocus, the others models fall back to the Snyder (geometric) blur.
        """
        self._buf['saccade_ratio_dark'] = 1.0
        self._buf['saccade_ratio_lit'] = 1.0

        # Clipping scales with the offset from the bundle centre: rhabdomeres near the axis don't move far enough laterally to clip
        off = self._bundle.offsets_um
        dist = np.linalg.norm(off - off[self._bundle.center_index], axis=1)
        clip_enabled = (dist / max(dist.max(), 1e-9)).astype(np.float32)
        self._buf['lateral_clipping'] = np.broadcast_to(clip_enabled, (self._N, self._R))

        ampl = self._bundle.ampl_ax_um
        if ampl == 0.0 or self._bundle.focal_um is None:
            return

        if isinstance(self._acceptance_model, WaveguideAcceptance):
            optics = self._rhab_optics()


            focal_um = np.clip(self._buf['focal_um'].astype(np.float64), 1e-6, None)
            f_number = focal_um / np.clip(self._buf['aperture_um'].astype(np.float64), 1e-6, None)
            h_lit = self._bundle.pupil_distance_um

            floor_dark = np.ones((self._N, self._R), dtype=np.float32)
            floor_lit = np.ones((self._N, self._R), dtype=np.float32)
            for r in range(self._R):

                common = dict(
                    f_number=f_number,
                    focal_um=focal_um,
                    v_number=float(optics.v_number[r]),
                    diameter_um=float(optics.diameter_um[r]),
                    wavelength_um=float(optics.wavelength_um[r]),
                )

                rest_dark = solve_per_lens(attr='d_half', h_um=np.inf, defocus_um=optics.defocus_um, ref_focal_um=optics.ref_focal_um, **common)
                moved_dark = solve_per_lens(attr='d_half', h_um=np.inf, defocus_um=optics.defocus_um, ref_focal_um=optics.ref_focal_um, shift_um=ampl, **common)

                floor_dark[:, r] = moved_dark / np.maximum(rest_dark, 1e-12)

                rest_lit = solve_per_lens(attr='d_half', h_um=h_lit, defocus_um=optics.defocus_um, ref_focal_um=optics.ref_focal_um, **common)
                moved_lit = solve_per_lens(attr='d_half', h_um=h_lit, defocus_um=optics.defocus_um, ref_focal_um=optics.ref_focal_um, shift_um=ampl, **common)
                floor_lit[:, r] = moved_lit / np.maximum(rest_lit, 1e-12)

            self._buf['saccade_ratio_dark'] = floor_dark
            self._buf['saccade_ratio_lit'] = floor_lit
            return

        # Snyder fallback: only the geometric blur recedes with the tip
        d_rest = np.clip(self._buf['focal_um'], 1e-6, None)[:, None]
        aperture = np.clip(self._buf['aperture_um'], 1e-6, None)[:, None]

        d_rhab = np.atleast_1d(self._bundle.diameters_um).astype(np.float64)[None, :]
        lam = np.atleast_1d(self._bundle.wavelengths_nm).astype(np.float64)[None, :] * 1e-3

        rho_diff = lam / aperture
        rest = np.hypot(np.arctan(d_rhab / d_rest), rho_diff)
        moved = np.hypot(np.arctan(d_rhab / (d_rest + ampl)), rho_diff)

        self._buf['saccade_ratio_dark'] = (moved / np.maximum(rest, 1e-12)).astype(np.float32)

        # Lit: same but with the pupil "narrowed" rhabdomere
        d_lit = self._lit_diameters()[None, :]
        rest_lit = np.hypot(np.arctan(d_lit / d_rest), rho_diff)
        moved_lit = np.hypot(np.arctan(d_lit / (d_rest + ampl)), rho_diff)
        self._buf['saccade_ratio_lit'] = (moved_lit / np.maximum(rest_lit, 1e-12)).astype(np.float32)

    # Public - Bundle alignment refinement (post-superposition)

    def refine_superposition(self,
        min_donors: int = 2,
        smooth_iters: int = 0,
        relax: float = 0.5,
        max_nudge_deg: float = 30.0,
        adjust_scale: bool = True,
        adjust_anisotropy: bool = False,
        rewire: bool = False,
        **rewire_kwargs
    ) -> 'Model':
        """
        Refines the geometric layout of individual ommatidium bundles to best match
        the topological neural-superposition wiring. Nudges bundle rotation (chi)
        and scale to minimise angular disparity between ideal receptor lines of sight
        and actual target lenses.

        Args:
            min_donors: int, min wired donors needed to trust an ommatidium
            smooth_iters: int, passes to smooth the correction over the lattice
            relax: float, under-relaxation parameter (1.0 = strict geometry solve)
            max_nudge_deg: float, maximum rotation allowed (degrees)
            adjust_scale: bool, whether to also dynamically stretch/shrink bundles
            adjust_anisotropy: bool, whether to optionally apply a continuous 2x2 affine shear/squish
            rewire: bool, whether to re-run the neural superposition wiring after adjusting the bundles
            **rewire_kwargs: kwargs to pass to wire_neural_superposition if rewire is True
        """
        refine_chi(self,
                   min_donors=min_donors,
                   smooth_iters=smooth_iters,
                   relax=relax,
                   max_nudge_deg=max_nudge_deg,
                   adjust_scale=adjust_scale,
                   adjust_anisotropy=adjust_anisotropy
                   )
        if rewire:
            wire_neural_superposition(self, apply=True, **rewire_kwargs)
        return self

    # Advanced properties

    @property
    def ref_aperture_um(self) -> Optional[float]:
        """Aperture of the reference lens the bundle's optics are defined for."""
        return self._ref_aperture_um

    @property
    def f_number(self) -> Optional[float]:
        """F-number shared by every lens (bundle focal length / reference aperture)."""
        if self._bundle.focal_um is None or self._ref_aperture_um is None:
            return None
        return self._bundle.focal_um / max(self._ref_aperture_um, 1e-6)

    @property
    def lens_packing(self) -> float:
        return self._lens_packing

    @lens_packing.setter
    def lens_packing(self, value: float) -> None:

        val = float(max(0.0, value))
        if self._lens_packing == val:
            return

        # Apertures depend on packing (rebuild the lattice then re-estimate)
        ioa_spacing = self._compute_lattice_properties()
        self._buf['aperture_um'] = self._estimate_apertures(ioa_spacing)

        # Maintain F-number
        f = self._buf['focal_um']
        d = self._buf['aperture_um']
        f_number = np.median(f / np.clip(d, 1e-6, None))

        self._buf['focal_um'] = self._buf['aperture_um'] * f_number

        # Recompute optics-dependent fields
        self._buf['rest_acc_angles'] = self._compute_acceptance(self._acceptance_model)
        self._buf['curr_acc_angles'] = self._buf['rest_acc_angles'].copy()

        self._bump_spatial_ver()

    @property
    def wiring_trace(self) -> Optional[dict]:
        return self._wiring_trace

    # High-level physiological and architectural properties

    @property
    def fused_rhabdoms(self) -> bool:
        """Whether the photoreceptors share a single fused central waveguide."""
        return self._bundle.fused_rhabdoms

    apposition = is_apposition = fused_rhabdoms

    @property
    def equatorial_discontinuity(self) -> bool:
        """
        Whether the eye features a dorsal/ventral anatomical equator.
        """
        for eye in self.eyes:
            chir = eye.chirality
            if np.any(chir > 0) and np.any(chir < 0):
                return True
        return False

    @property
    def has_microsaccades(self) -> bool:
        """
        Whether the ommatidia have non-zero photomechanical actuation capabilities.
        """
        max_lat = float(np.max(np.abs(self._buf['ampl_lateral'])))
        max_ax = float(np.max(np.abs(self._buf['ampl_axial'])))
        return max_lat > 1e-6 or max_ax > 1e-6

    # Quick groups getters

    @property
    def eyes(self) -> List['EyeView']:
        return list(self._eyes)

    def eyes_by_side(self, side: str) -> List['EyeView']:
        """All eyes on a given side ('left', 'right', or 'midline')."""
        return [e for e in self._eyes if e.side == str(side)]

    @property
    def left_eyes(self) -> List['EyeView']:
        return self.eyes_by_side('left')

    @property
    def right_eyes(self) -> List['EyeView']:
        return self.eyes_by_side('right')

    @property
    def midline_eyes(self) -> List['EyeView']:
        return self.eyes_by_side('midline')

    def ommatidia_by_side(self, side: str) -> 'OmmatidiumView':
        """All ommatidia belonging to eyes on the given side."""
        eyes = self.eyes_by_side(side)
        if not eyes:
            return OmmatidiumView(self, np.empty(0, dtype=np.intp))
        return OmmatidiumView(self, np.concatenate([e.indices for e in eyes]))

    @property
    def left_ommatidia(self) -> 'OmmatidiumView':
        return self.ommatidia_by_side('left')

    @property
    def right_ommatidia(self) -> 'OmmatidiumView':
        return self.ommatidia_by_side('right')

    @property
    def midline_ommatidia(self) -> 'OmmatidiumView':
        return self.ommatidia_by_side('midline')


##

if __name__ == '__main__':

    from rhabdoforge.compound_eyes.rhabdomeres import drosophila_bundle

    model = Model.from_sphere(n=500)

    print(model)
    print(f"  Total receptors: {model.size}")
    print(f"  Eyes: {model.eyes}")

    # Drosophila with flow direction
    droso = drosophila_bundle()

    model = Model.from_sphere(
        n=1600,
        bundle=droso,
        flow_direction=[1.0, 0.0, 0.0],  # Anterior flow
    )
    print(model)

    print(f"  Bundle orientations (first 5): {model[:5].bundle_orientation}")
    print(f"  Chiralities (first 5): {model[:5].chirality}")
    print(f"  Neural superposition: {model.neural_superposition}")
    print(f"  Cartridges[0] receptors: {model.cartridges[0].rhabdomeres}")