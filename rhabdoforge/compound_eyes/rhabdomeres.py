import warnings
from typing import TYPE_CHECKING, Optional, Tuple, Union
import numpy as np
from numpy.typing import ArrayLike

from rhabdoforge.utils import broadcast_1d
from rhabdoforge.compound_eyes.helpers.acceptance import N_RHABDOMERE_FLY, N_SURROUND_FLY
from rhabdoforge.compound_eyes.helpers.spectral import RGB_NM, opsin_sensitivity

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class RhabdomereBundle:
    """
    Model of the rhabdomere bundle (inside a single ommatidium).

    Args:
        - name: str, Identifier (e.g. species name).
        - offsets_um: (R, 2) array_like, Rhabdomere offsets in the focal plane (μm),
            relative to the optical axis. R is the bundle size.
        - diameters_um: float or (R,) array_like, Waveguide diameters (μm). Scalar broadcasts.
        - focal_um: float (optional), Lens focal length (μm), measured from the ommatidium position
            (which the model treats as the lens' nodal point [TODO: CHANGE THAT]). Lever arm converting focal-plane
            offsets into angular shifts, and the distance at which the Snyder acceptance angle is
            evaluated. Required when R > 1.
        - pupil_distance_um: float, How close the pupil's screening-pigment granules sit to the
            rhabdomere boundary when fully light-adapted (μm). Waveguide models read it as the modal pigment overlap,
            other models as a geometric shrink of the rhabdomere.
            0.0 is the mathematical extreme (and probably unrealistic), ~0.2 reproduces the ~6x sensitivity
            drop Stavenga 2004 reports for Musca.
        - ref_aperture_um: float (optional), Aperture (μm) of the reference lens that focal_um, tip_distance_um
            and focal_plane_um are defined for. Sets the bundle's F-number (focal_um / ref_aperture_um), and the
            lattice's lenses are then scaled to it (focal = F-number * aperture, tip defocus scales with focal length).
            None: the reference lens is the lattice's median lens.
        - tip_distance_um: float (optional), Distance from the lens' rear surface to the rhabdomere
            tip at rest (μm). The tip normally sits short of the focal plane, and contraction moves
            it towards focus. Construction-time only. Defaults to focal_um.
        - focal_plane_um: float (optional), Distance from the lens' rear surface to the image focal
            plane (μm), same frame as tip_distance_um. The difference between the two is the tip's
            defocus, which broadens Δρ. Defaults to tip_distance_um (i.e. tip in focus).
        - sensitivity: scalar, (3,), (R,), or (R, 3) array_like, Spectral multipliers (UV, Green, Blue).
            UV (slot 0) is rendered in the red sub-pixel of the output.
                scalar: applied uniformly to (R, 3)
                (3,)  : per-channel, broadcast to all receptors
                (R,)  : per-receptor grayscale, tiled across channels
                (R, 3): explicit per-receptor, per-channel values
        - wavelengths_nm: float or (R,) array_like, Per-receptor peak wavelengths (nm). Scalar broadcasts.
        - n_rhabdomere, n_surround: float or (R,) array_like, Refractive indices of the rhabdomere
            interior and the surrounding medium. Only used by waveguide acceptance models (they
            set the numerical aperture and hence the LP mode count). Default to Stavenga's fly values.
        - tau_membrane: float, Membrane RC integration time (s).
        - tau_return: float, Time constant of the microsaccade's exponential return (s).
        - move_duration, return_duration: float, Fixed durations of the microsaccade's ballistic
            move-out and interruptible return phases (s)
        - tau_fast, tau_adapt: float, Fast and slow adaptation EMA times (s).
        - tau_pupil: float, Pupil granule migration EMA time (s), decoupled from tau_adapt.
        - ampl_lat_um, ampl_ax_um: float, Max lateral / axial tip displacement at full microsaccade drive (μm).
        - clip_ratio: float, Non-optical RF clipping at full rhabdomere-aperture offset
            (1.0 = pure optics).
        - aperture_follow: float, Swing effect: fraction of the rhabdomere's lateral movement
            followed by the cone/pigment aperture. Only their relative offset vignettes, so
            1.0 never clips and 0.0 clips as if the aperture were fixed.
        - center_index: int, Index of the central rhabdomere (e.g. R7/8 in Drosophila is index 6). It is the
            geometric reference of the bundle, and can't be part of the superposed rhabdomeres.
        - superposed_indices: array-like of int, optional. Rhabdomeres wired across ommatidia by neural superposition
            (e.g. R1-R6 in Drosophila). All others stay with their own ommatidium. Empty or None
            means no neural superposition for this bundle.
        - major_axis: float or (int, int), optional. Defines the bundle's major structural axis.
            If (int, int): indices of the two rhabdomeres whose line is the major axis.
            If float: the major-axis angle directly (deg, mod 180).
            If None: the major axis is taken as the bundle's longest axis (origin -> furthest
            rhabdomere). For a collapsed or symmetrical bundle this is degenerate, and an
            arbitrary axis (0 rad) is assigned.
        - alignment_offset: float or (int, int), Optional. Target angle (deg, mod 180) between the major
            axis and the external alignment reference. A float is the magnitude directly, an (int, int)
            rhabdomere pair derives it from the angle of that line relative to the major axis.
    """

    def __init__(self,
                 name: str = 'Simple',
                 offsets_um: ArrayLike = ((0.0, 0.0),),
                 diameters_um: Union[float, ArrayLike] = 2.0,
                 focal_um: Optional[float] = 20.0,
                 ref_aperture_um: Optional[float] = None,
                 tip_distance_um: Optional[float] = None,
                 focal_plane_um: Optional[float] = None,
                 pupil_distance_um: float = 0.2,
                 sensitivity: Union[float, ArrayLike] = 1.0,
                 wavelengths_nm: Union[float, ArrayLike] = 540.0,
                 n_rhabdomere: Union[float, ArrayLike] = N_RHABDOMERE_FLY,
                 n_surround: Union[float, ArrayLike] = N_SURROUND_FLY,
                 fused_rhabdoms: bool = False,
                 tau_membrane: float = 0.0,
                 move_duration: float = 0.100,
                 return_duration: float = 0.950,
                 tau_fast: float = 0.005,
                 tau_adapt: float = 0.050,
                 tau_pupil: float = 2.0,
                 tau_return: float = 0.190,
                 ampl_lat_um: float = 2.0,
                 ampl_ax_um: float = 2.0,
                 clip_ratio: float = 1.0,
                 aperture_follow: float = 0.5,
                 center_index: int = 0,
                 superposed_indices: Optional[ArrayLike] = None,
                 major_axis: Union[float, Tuple[int, int], None] = None,
                 alignment_offset: float = 0.0,
                 saccade_offset: Union[float, Tuple[int, int], None] = None,
                 ):

        self.name = str(name)
        self.focal_um = float(focal_um) if focal_um is not None else None
        self.ref_aperture_um = float(ref_aperture_um) if ref_aperture_um is not None else None

        # Resting tip position, should be short of the focal plane
        if tip_distance_um is not None:
            self.tip_distance_um = float(tip_distance_um)
        else:
            self.tip_distance_um = self.focal_um

        # Image focal plane. Unset = tip is in focus
        self.focal_plane_um = float(focal_plane_um) if focal_plane_um is not None else self.tip_distance_um

        self.pupil_distance_um = float(pupil_distance_um)
        self.fused_rhabdoms = bool(fused_rhabdoms)

        # Signed tip defocus (negative = lens side of focus), for waveguide models
        self.tip_defocus_um = self.tip_distance_um - self.focal_plane_um

        self.tau_membrane = float(tau_membrane)
        self.move_duration = float(move_duration)
        self.return_duration = float(return_duration)
        self.tau_fast = float(tau_fast)
        self.tau_adapt = float(tau_adapt)
        self.tau_pupil = float(tau_pupil)
        self.tau_return = float(tau_return)
        self.ampl_lat_um = float(ampl_lat_um)
        self.ampl_ax_um = float(ampl_ax_um)

        self._clip_ratio = float(min(max(0.0, clip_ratio), 1.0))
        self.aperture_follow = float(min(max(0.0, aperture_follow), 1.0))

        self.offsets_um = np.atleast_2d(np.asarray(offsets_um, dtype=np.float32)).reshape(-1, 2)
        R = self.offsets_um.shape[0]

        self.center_index = int(center_index)

        # Alignment: major axis is a line (mod 180) so the offset is |.| mod 180

        self.diameters_um = broadcast_1d(diameters_um, R, 'diameters_um')
        self.wavelengths_nm = broadcast_1d(wavelengths_nm, R, 'wavelengths_nm')
        self.n_rhabdomere = broadcast_1d(n_rhabdomere, R, 'n_rhabdomere')
        self.n_surround = broadcast_1d(n_surround, R, 'n_surround')
        self.sensitivity = self._resolve_sensitivity(sensitivity, R)

        # Validation
        if not (0 <= self.center_index < R):
            raise ValueError(f'center_index={self.center_index} out of range for R={R}')

        superposed = np.unique(np.asarray([] if superposed_indices is None else superposed_indices, dtype=np.intp).ravel())

        if superposed.size and not (0 <= superposed[0] and superposed[-1] < R):
            raise ValueError(f'superposed_indices={superposed.tolist()} out of range for R={R}')

        if self.center_index in superposed:
            raise ValueError(f'center_index={self.center_index} cannot be in superposed_indices')

        self._superposed_indices = superposed

        # Major axis: None (auto longest) | float (angle deg, mod 180) | (int, int) rhabdomere indices.
        if major_axis is None:
            r2 = np.einsum('ij,ij->i', self.offsets_um, self.offsets_um)
            self._major_axis_rad = self._line_angle(self.offsets_um[int(np.argmax(r2))])

        elif hasattr(major_axis, '__len__') and not isinstance(major_axis, str) and len(major_axis) == 2:
            i1, i2 = int(major_axis[0]), int(major_axis[1])

            if not (0 <= i1 < R and 0 <= i2 < R):
                raise ValueError(f'major_axis=({i1},{i2}) out of range for R={R}')
            if R > 1 and i1 == i2:
                warnings.warn(
                    f"RhabdomereBundle '{self.name}': major_axis=({i1},{i2}) are identical, "
                    "falling back to an arbitrary major axis.",
                    stacklevel=2,
                )
            self._major_axis_rad = self._line_angle(self.offsets_um[i2] - self.offsets_um[i1])

        else:
            self._major_axis_rad = float(np.deg2rad(abs(float(major_axis)) % 180.0))

        # Offsets from the major axis (deg, mod 180)
        self.alignment_offset_deg = self._resolve_offset_deg(alignment_offset, 'alignment_offset')
        self.saccade_offset_deg = self._resolve_saccade_offset_deg(saccade_offset)

        if R > 1 and self.focal_um is None:
            warnings.warn(
                f"RhabdomereBundle '{self.name}': R={R} but focal_um is None. "
                "Receptor directions cannot be computed without it.",
                stacklevel=2,
            )

    # Construction helpers

    @staticmethod
    def _resolve_sensitivity(sensitivity: Union[float, ArrayLike], R: int) -> np.ndarray:

        spec = np.atleast_1d(np.asarray(sensitivity, dtype=np.float32))

        if spec.ndim == 1:
            if spec.size == 1:
                return np.full((R, 3), spec.item(), dtype=np.float32)
            if spec.size == 3:
                return np.tile(spec, (R, 1)).astype(np.float32)
            if spec.size == R:
                return np.column_stack([spec, spec, spec]).astype(np.float32)
            raise ValueError(f'1D sensitivity must be size 1, 3, or R={R}, got {spec.size}.')

        if spec.ndim == 2:
            if spec.shape == (R, 3):
                return spec.astype(np.float32).copy()
            raise ValueError(f'2D sensitivity must be shape ({R}, 3), got {spec.shape}.')

        raise ValueError('Sensitivity must be a scalar, 1D, or 2D array.')

    @staticmethod
    def _line_angle(delta: ArrayLike) -> float:
        """Undirected line angle of a 2-vector, in [0, pi), 0.0 if degenerate (collapsed)."""
        delta = np.asarray(delta, dtype=float)
        if float(delta @ delta) < 1e-12:
            return 0.0

        return float(np.arctan2(delta[1], delta[0]) % np.pi)

    def _offset_from_indices(self, spec: Union[float, Tuple[int, int], None], name: str) -> Optional[float]:
        """
        If spec is an (int, int) rhabdomere pair, return the angle of that line
        relative to the major axis (deg, in [0, 180)). Otherwise return None.
        """
        if spec is None or isinstance(spec, str) or not hasattr(spec, '__len__') or len(spec) != 2:
            return None

        R = self.offsets_um.shape[0]
        j1, j2 = int(spec[0]), int(spec[1])

        if not (0 <= j1 < R and 0 <= j2 < R):
            raise ValueError(f'{name} indices=({j1},{j2}) out of range for R={R}')

        axis_rad = self._line_angle(self.offsets_um[j2] - self.offsets_um[j1])
        return float(np.rad2deg((axis_rad - self._major_axis_rad) % np.pi))

    def _resolve_offset_deg(self, spec: Union[float, Tuple[int, int]], name: str) -> float:
        """
        Resolve an axis offset from the major axis (deg, in [0, 180)).
        """
        from_idx = self._offset_from_indices(spec, name)
        return from_idx if from_idx is not None else abs(float(spec)) % 180.0

    def _resolve_saccade_offset_deg(self, spec: Union[float, Tuple[int, int], None]) -> float:
        """
        Resolve the saccade axis offset from the major axis (deg, in [0, 180)).
        """
        from_idx = self._offset_from_indices(spec, 'saccade_offset')
        if from_idx is not None:
            return from_idx
        if spec is not None:
            return abs(float(spec)) % 180.0

        # Default: minor principal axis of the offset cloud
        pts = self.offsets_um - self.offsets_um.mean(axis=0)
        if float(np.max(np.einsum('ij,ij->i', pts, pts))) < 1e-12:
            return 0.0      # collapsed -> arbitrary

        cov = pts.T @ pts
        _, evecs = np.linalg.eigh(cov)   # ascending eigenvalues
        minor = evecs[:, 0]              # smallest spread

        return float(np.rad2deg((self._line_angle(minor) - self._major_axis_rad) % np.pi))

    # Size / lookup / repr

    def __repr__(self) -> str:
        return (
            f"RhabdomereBundle(name={self.name!r}, R={self.count}, center={self.center_index}, "
            f"major axis={self.major_axis_deg:.1f}°, "
            f"alignment offset={self.alignment_offset_deg:.1f}°, "
            f"saccade offset={self.saccade_offset_deg:.1f}°)"
        )

    def __len__(self) -> int:
        return self.offsets_um.shape[0]

    @property
    def count(self) -> int:
        """Number of rhabdomeres in this bundle."""
        return len(self)

    @property
    def center(self) -> np.ndarray:
        """Central rhabdomere position (x, y) in the focal plane (μm)."""
        return self.offsets_um[self.center_index]

    @property
    def indices(self) -> np.ndarray:
        """Indices of all rhabdomeres."""
        return np.arange(self.count, dtype=np.intp)

    @property
    def superposed_indices(self) -> np.ndarray:
        """Indices of rhabdomeres wired across ommatidia by neural superposition."""
        return self._superposed_indices

    @property
    def has_superposition(self) -> bool:
        """Whether this bundle is wired by neural superposition."""
        return self._superposed_indices.size > 0

    @property
    def unpooled_indices(self) -> np.ndarray:
        """Indices of rhabdomeres that stay with their own ommatidium."""
        return np.setdiff1d(self.indices, self._superposed_indices)

    @property
    def peripheral_indices(self) -> np.ndarray:
        """Alias to superposed_indices"""
        return self._superposed_indices
    # TODO: Can remove this alias eventually

    # Axes / alignment

    @property
    def major_axis_rad(self) -> float:
        """Main structural axis angle in the focal plane (rad, in [0, pi), it is a line)."""
        return self._major_axis_rad

    @property
    def major_axis_deg(self) -> float:
        return float(np.rad2deg(self._major_axis_rad))

    @property
    def alignment_offset_rad(self) -> float:
        """Target major-axis offset from the external reference (rad, in [0, pi))."""
        return float(np.deg2rad(self.alignment_offset_deg))

    @property
    def saccade_offset_rad(self) -> float:
        """Saccade axis offset from the major axis (rad, in [0, pi))."""
        return float(np.deg2rad(self.saccade_offset_deg))

    @property
    def saccade_axis_rad(self) -> float:
        """Saccade axis angle in the anatomical focal plane (rad, in [0, pi), it is a line)."""
        return float((self._major_axis_rad + self.saccade_offset_rad) % np.pi)

    @property
    def saccade_axis_deg(self) -> float:
        return float(np.rad2deg(self.saccade_axis_rad))

    # RF clipping

    @property
    def clip_ratio(self) -> float:
        return self._clip_ratio

    @clip_ratio.setter
    def clip_ratio(self, val: float):
        self._clip_ratio = float(min(max(0.0, val), 1.0))

    # Spectral accessors

    @property
    def sensitivity_uv(self) -> np.ndarray:
        return self.sensitivity[:, 0]

    @property
    def sensitivity_g(self) -> np.ndarray:
        return self.sensitivity[:, 1]

    @property
    def sensitivity_b(self) -> np.ndarray:
        return self.sensitivity[:, 2]

    # Geometry transforms

    def rotated_offsets(
            self,
            chi: ArrayLike,
            chirality: ArrayLike = 1.0,
            scale: Optional[Union[float, ArrayLike]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Orient the bundle so its major axis points at chi in each lens's
        (right, up) tangent frame, optionally mirrored by chirality.

        Args:
            - chi: (N,) array_like, Per-lens major-axis bearing (rad).
            - chirality: (N,) array_like or float, Per-lens handedness (+1 or -1). Defaults to +1 (no flip).
            - scale: (N,) array, float, or None. If provided, scales the spread of the receptors about the center_index.

        Returns:
            rot_dx, rot_dy: (N, R) arrays, Per-(lens, receptor) focal-plane offsets.
        """
        off = np.asarray(self.offsets_um)

        # Optional scaling about the centre
        if scale is not None:
            s = np.asarray(scale)
            if s.ndim > 0:
                s = s.reshape(-1, 1, 1)
            c = off[self.center_index]
            off = c + s * (off - c)

        dx = off[..., 0]
        dy = off[..., 1]

        # To canonical frame: rotate by -major_axis_rad so the major axis lies along +x
        m = self.major_axis_rad
        cos_m, sin_m = np.cos(m), np.sin(m)
        u = cos_m * dx + sin_m * dy
        v = -sin_m * dx + cos_m * dy

        # Chirality: reflect across the major axis (v -> -v) where chirality == -1
        chir = np.asarray(chirality, dtype=np.float32).reshape(-1, 1)
        v = chir * v

        # Rotate the (possibly mirrored) canonical bundle to chi
        chi = np.asarray(chi, dtype=np.float32).reshape(-1)
        cos_c = np.cos(chi)[:, np.newaxis]
        sin_c = np.sin(chi)[:, np.newaxis]

        rot_dx = cos_c * u - sin_c * v
        rot_dy = sin_c * u + cos_c * v

        return rot_dx, rot_dy

    # Visualisation

    def plot(self,
            spectral: bool = False,
            raw_orientation: bool = True,
            chi: float = 0.0,
            chirality: float = 1.0,
            degrees: bool = False,
        ) -> Tuple['Figure', 'Axes']:
        """
        Quick visual of the bundle and its major / saccade / alignment axes.

        Args:
            spectral: colour receptors by spectral sensitivity instead of index.
            raw_orientation: if True, shows offsets as supplied (anatomical frame).
                If False, shows the oriented view via `rotated_offsets` (the bundle
                taken to canonical form then placed at `chi` / `chirality`) inside a
                mod-180 orientation dial with chi = 0 at the top.
            chi: major-axis bearing (rad) to place the bundle at. Only when raw_orientation=False.
            chirality: +1 or -1 handedness. Only when raw_orientation=False.
        """
        import matplotlib.pyplot as plt

        if degrees:
            chi = np.deg2rad(chi)

        if raw_orientation:
            offsets = np.asarray(self.offsets_um, dtype=float)
            major_angle = self.major_axis_rad
            saccade_angle = self.saccade_axis_rad
            align_angle = (self.major_axis_rad - self.alignment_offset_rad) % np.pi
            disp_rot = 0.0

        else:
            rot_dx, rot_dy = self.rotated_offsets(
                np.full(1, chi, dtype=np.float32),
                chirality=np.full(1, chirality, dtype=np.float32),
            )

            offsets = np.stack([rot_dx[0], rot_dy[0]], axis=-1).astype(float)
            major_angle = chi

            # Chirality reflects saccade / alignment axes across the major axis
            saccade_angle = chi + chirality * self.saccade_offset_rad
            align_angle = chi - chirality * self.alignment_offset_rad
            # Display rotation: put chi = 0 at the top (pure +90°, so chirality is preserved)
            disp_rot = np.pi / 2.0

        # Rotate the receptor cloud into display coordinates
        cr, sr = np.cos(disp_rot), np.sin(disp_rot)
        offsets_disp = offsets @ np.array([[cr, sr], [-sr, cr]])

        fig, ax = plt.subplots(figsize=(6, 6))
        max_sens = float(np.max(self.sensitivity))
        norm = max_sens if max_sens > 0 else 1.0

        radii = np.linalg.norm(offsets, axis=1) if self.count else np.zeros(1)
        max_r = max(float(radii.max()), float(self.diameters_um.max()) * 0.5)
        if max_r < 1e-6:
            max_r = 1.0

        has_axes = self.count > 1 and float(radii.max()) > 1e-6
        dial_r = max_r * 1.3
        extent = dial_r * (1.28 if not raw_orientation else 1.05)

        # Orientation dial: mod-180 clock face, 0 at top (aligned mode only)
        if not raw_orientation:
            ax.add_patch(plt.Circle((0, 0), dial_r, fill=False, ec='0.6', lw=1.0, zorder=0))

            for s_deg in range(0, 360, 15):
                s = np.deg2rad(s_deg)

                dvec = np.array([np.cos(s), np.sin(s)])
                major = (s_deg % 30 == 0)
                t0 = dial_r * (0.93 if major else 0.965)

                ax.plot([t0 * dvec[0], dial_r * dvec[0]], [t0 * dvec[1], dial_r * dvec[1]],
                        color='0.55', lw=1.2 if major else 0.7, zorder=0)
                if major:
                    # Dial value: 0 at top (screen 90°), increasing CCW with chi, mod 180
                    val = int(round((s_deg - 90) % 180))
                    ax.text(*(dial_r * 1.1 * dvec), f'{val}', color='0.4', fontsize=6.5,
                            ha='center', va='center', zorder=0)

        # Receptors
        for r in range(self.count):
            pos = offsets_disp[r]
            d = self.diameters_um[r]

            if spectral:
                uv, g, b = self.sensitivity[r] / norm
                color = [float(uv), float(g), float(min(1.0, b + uv))]
            else:
                color = plt.cm.viridis(r / max(1, self.count - 1))

            ax.add_patch(plt.Circle(pos, d / 2, alpha=0.5, color=color, label=f"R{r + 1}"))
            edge = 'white' if spectral else color
            ax.scatter(*pos, color=color, edgecolor=edge, s=30, linewidth=0.5, zorder=3)

        # Axes: major (black), saccade (green), alignment (blue) + small coloured labels
        if has_axes:
            for angle, name, col, ls in (
                (major_angle,   'major', 'black', '--'),
                (saccade_angle, 'sacc',  'green', ':'),
                (align_angle,   'align', 'blue',  ':'),
            ):
                a = angle + disp_rot
                dx, dy = np.cos(a), np.sin(a)
                ax.plot([-extent * dx, extent * dx], [-extent * dy, extent * dy],
                        color=col, linestyle=ls, alpha=0.85, lw=1.4, zorder=2)

                val = np.rad2deg(angle) % 180.0
                ax.text(dial_r * 0.82 * dx, dial_r * 0.82 * dy, f'{name} {val:.0f}°',
                        color=col, fontsize=7, ha='center', va='center', zorder=4,
                        bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=col, lw=0.6, alpha=0.85))

        ax.set_aspect('equal')
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)

        mode = 'as supplied' if raw_orientation else 'aligned'
        title = f'Bundle: {self.name} (R={self.count}, {mode}'
        if not raw_orientation:
            title += f', $\\chi$={np.rad2deg(chi):.0f}°, chir={int(chirality):+d}'
        title += ')'
        ax.set_title(title)
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=7, title='Receptors')

        if spectral:
            ax.set_facecolor('#222222')
            fig.patch.set_facecolor('#222222')
            ax.grid(True, alpha=0.2, color='white')
            ax.title.set_color('white')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_edgecolor('white')
        else:
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig, ax


## =====================================================================================================================
#
# Built-in bundle: Drosophila melanogaster
# (values inspired from Kemppainen et al., 2022)

def drosophila_bundle(name: str = 'Drosophila', split_r78: bool = False) -> RhabdomereBundle:
    """
    Reference Drosophila melanogaster bundle.

    By default R7 and R8 are merged in a single central slot (R7/8, UV-biased). With `split_r78=True` they are
    two separate slots (R7 and R8) stacked on the optical axis. In both cases R1-6 are wired by neural superposition.
    The R8 peak (Rh5, ~437 nm) is a placeholder.
    """

    wavelengths = [480.0, 480.0, 480.0, 480.0, 480.0, 480.0, 350.0]

    # Opsin template sampled at the RGB channel wavelengths (this should be kept in sync with the renderer's channel_wavelengths_nm)

    # Temporary: dev UV textures are encoded as red, so the UV peak (R7/8) is placed in the red channel
    # peaks = list(wavelengths)
    # peaks[6] = RGB_NM[0]
    # sensitivity = opsin_sensitivity(peaks, RGB_NM)

    # R1-R6 panchromatic, R7/8 from the template
    sensitivity = np.ones((7, 3), dtype=np.float32)
    sensitivity[6] = opsin_sensitivity(RGB_NM[0], RGB_NM)[0]

    offsets = [
        [-1.6881,  1.0273],   # R1
        [-1.8046, -0.9934],   # R2
        [-1.7111, -2.9717],   # R3
        [-0.0025, -1.9261],   # R4
        [ 1.6690, -0.9493],   # R5
        [ 1.6567,  0.9762],   # R6
        [ 0.0045, -0.0113],   # R7/8 (central)
    ]

    # Geometric means of minor and major axes obtained from redigitising Juusola et al. 2017' Appendix 5 Fig. 1
    diameters = [1.97776759, 1.66796322, 1.63865270, 1.66139302, 1.73640129, 1.92751097, 1.29170464]

    if split_r78:
        # R8 sits right below R7 on the same axis: same position and size, its own opsin
        offsets.append(offsets[6])
        diameters.append(diameters[6])
        wavelengths.append(437.0)
        sensitivity = np.vstack([sensitivity, opsin_sensitivity(wavelengths[7], RGB_NM)])

    return RhabdomereBundle(
        name=name,
        offsets_um=offsets,
        diameters_um=np.array(diameters),

        # R1-6 are Rh1 (lambda_max ~480 nm), the merged R7/8 slot is UV-biased (Rh3/Rh4)
        wavelengths_nm=wavelengths,

        sensitivity=sensitivity,
        focal_um=20.6,              # Object focal length = posterior nodal distance (Stavenga 2003b, Appendix 1)
        ref_aperture_um=16.0,       # Lens aperture those distances refer to (F = 1.288)
        tip_distance_um=17.0,       # Resting tip-to-lens distance (Kemppainen 2022, Table S6)
        focal_plane_um=21.33,       # same frame (Kemppainen 2022: 'dzc=17, f at dz=21.33')
        tau_membrane=0.005,
        move_duration=0.100,        # Ballistic move duration (Juusola 2017 Appendix 8: "100 ms")
        tau_return=0.190,           # Measured mean recovery time constant (Juusola 2017)
        return_duration=0.950,      # Settling cut-off, ~5*tau_return
        tau_fast=0.005,
        tau_adapt=0.100,
        tau_pupil=2.0,             # Pupil optical time constant (Stavenga 2004)
        ampl_lat_um=1.25,           # Average microsaccade move (Kemppainen 2022 suppl)
        ampl_ax_um=2.0,             # Axial move 17->19 μm (Kemppainen 2022, Table S6)
        center_index=6,
        superposed_indices=range(6),
        major_axis=(2, 5),          # R3-R6 line
        alignment_offset=81.0,      # major axis sits ~81° (mod 180) off the flow reference
        saccade_offset=28.6,        # ~R1-R2-R3 line, offset from the major axis
    )


def honeybee_bundle(name: str = 'Honeybee') -> RhabdomereBundle:
    """
    Reference Apis mellifera (honeybee) worker bundle.
    Fused rhabdoms: all 9 photoreceptors contribute to a single central waveguide.
    """

    # TODO: double check the values in this bundle

    # 9 photoreceptors (R1-R9)
    # Most common ommatidium type (Type I):
    # - 4 Green cells (R1, R4, R5, R8)
    # - 2 UV cells (R2, R3)
    # - 2 Blue cells (R6, R7)
    # - 1 Basal cell (R9) - typically UV or Green

    # Sensitivities in [UV, Green, Blue] channels
    # sens = np.zeros((9, 3), dtype=np.float32)
    # sens[[1, 2]] = [1.0, 0.0, 0.0]              # UV
    # sens[[5, 6]] = [0.0, 0.0, 1.0]              # Blue
    # sens[[0, 3, 4, 7, 8]] = [0.0, 1.0, 0.0]     # Green

    sens = np.ones((9, 3), dtype=np.float32)    # Using human colours for now

    wavelengths = np.zeros(9, dtype=np.float32)
    wavelengths[[1, 2]] = 340.0
    wavelengths[[5, 6]] = 436.0
    wavelengths[[0, 3, 4, 7, 8]] = 540.0

    # Fused rhabdoms: all receptors share the optical center
    offsets = np.zeros((9, 2), dtype=np.float32)

    return RhabdomereBundle(
        name=name,
        fused_rhabdoms=True,
        offsets_um=offsets,
        diameters_um=2.2,   # fused rhabdom diameter
        focal_um=105.0,      # apposition eye focal length
        sensitivity=sens,
        wavelengths_nm=wavelengths,
        ampl_lat_um=0.0,
        ampl_ax_um=0.0,
        center_index=8,             # R9 is the basal cell
        major_axis=None,            # collapsed bundle -> arbitrary axis
        alignment_offset=0.0,
    )


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    b = drosophila_bundle()

    print(b)
    print(f"  Major axis:        {b.major_axis_deg:.1f}°")
    print(f"  Alignment offset:  {b.alignment_offset_deg:.1f}°")
    print(f"  Saccade offset:    {b.saccade_offset_deg:.1f}° (axis at {b.saccade_axis_deg:.1f}°)")
    print(f"  UV sensitivity per cell: {b.sensitivity_uv}")

    b.plot(raw_orientation=False, chi=-45.0, chirality=1.0, degrees=True)

    plt.show()