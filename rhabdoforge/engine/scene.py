import OpenGL
OpenGL.ERROR_CHECKING = False
from OpenGL.GL import *

from typing import TYPE_CHECKING, Dict, List, Optional, Union, Sequence, Set, Tuple
from collections import Counter
import itertools
from numpy.typing import ArrayLike
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh
from pyglm import glm

from rhabdoforge.types import AssetType, WORLD_UP, WORLD_BACKWARD, WORLD_RIGHT
from rhabdoforge.engine.lights import Sun, Light, DirectionalLight, PointLight, AreaLight
from rhabdoforge.engine.movement import TransformMixin, resolve_axis
from rhabdoforge.engine.materials_utils import load_exr_equirect, sh_irradiance, get_exr_sun
from rhabdoforge.utils import pretty_size, resolve_path

if TYPE_CHECKING:
    from PIL.ImageFile import ImageFile


def trimesh_from_arrays(
    vertices: np.ndarray,
    faces: Optional[np.ndarray] = None,
    normals: Optional[np.ndarray] = None,
    vertex_colors: Optional[np.ndarray] = None,
    uv_coords: Optional[np.ndarray] = None,
    texture_image: Optional[Image.Image] = None
) -> Optional[Union[trimesh.Trimesh, trimesh.PointCloud]]:
    """
    Creates a trimesh.Trimesh object from numpy arrays

    Args:
        vertices (np.ndarray): N x 3 array of vertex positions.
        faces (np.ndarray, optional): M x 3 (or M x N_verts_per_face) array of face indices.
                                      If None, a point cloud is created or faces are inferred by trimesh.
        normals (np.ndarray, optional): N x 3 array of vertex normals. Will be calculated by trimesh
                                        if not provided or invalid.
        vertex_colors (np.ndarray, optional): N x 3 (RGB) or N x 4 (RGBA) array of vertex colors.
                                              Values can be 0-255 (uint8) or 0.0-1.0 (float).
        uv_coords (np.ndarray, optional): N x 2 array of UV texture coordinates.
        texture_image (PIL.Image.Image, optional): A PIL Image object to be used as a texture.
                                                   Requires uv_coords to be applied.

    Returns:
        trimesh.Trimesh: A trimesh object created from the provided data.
                         (or None if an error occurs)
    """

    if vertices is None or vertices.ndim != 2 or vertices.shape[1] != 3:
        print("Error: 'vertices' must be an N x 3 numpy array.")
        return None

    try:
        is_mesh = faces is not None and faces.ndim == 2 and faces.shape[1] >= 3

        mesh_kwargs = {'vertices': vertices}
        if is_mesh:
            mesh_kwargs['faces'] = faces
        else:
            print("Info: No valid faces provided. Creating a trimesh.PointCloud object.")

        if normals is not None:
            if normals.shape != vertices.shape:
                print("Warning: 'normals' shape does not match 'vertices' shape. Ignoring provided normals.")
            else:
                mesh_kwargs['vertex_normals'] = normals

        # visual attributes (colours, UVs, texture)
        visual_args = {}

        if uv_coords is not None:
            if uv_coords.shape[0] == vertices.shape[0] and uv_coords.shape[1] == 2:
                visual_args['uv'] = uv_coords

                if texture_image is not None:

                    material = trimesh.visual.material.SimpleMaterial(image=texture_image)

                    visual_args['material'] = material
                    # print('Info: Texture image and UV coordinates provided.')
                # TODO: Use a proper logger
                # else:
                #     print(
                #         'Info: UV coordinates provided but no texture image. Model will have UVs but no visual texture.')
            else:
                print("Warning: 'uv_coords' count or shape does not match 'vertices'. Ignoring provided UVs.")
        elif texture_image is not None and uv_coords is None:
            print('Warning: Texture image provided but no UV coordinates. Texture will not be applied visually.')

        if vertex_colors is not None:
            if vertex_colors.shape[0] == vertices.shape[0] and vertex_colors.shape[1] in [3, 4]:
                visual_args['vertex_colors'] = vertex_colors
                print('Info: Vertex colors provided.')
            else:
                print("Warning: 'vertex_colors' count or shape does not match 'vertices'. Ignoring provided colors.")

        if 'uv' in visual_args or 'material' in visual_args:
            if is_mesh:
                mesh_kwargs['visual'] = trimesh.visual.TextureVisuals(**visual_args)

            else:
                print("Warning: Texture/UVs provided for a PointCloud. trimesh.PointCloud does not directly "
                    "support TextureVisuals. Visual information will be limited to vertex colors if provided.")

        elif 'vertex_colors' in visual_args:
            mesh_kwargs['vertex_colors'] = visual_args['vertex_colors']

        if is_mesh:
            model = trimesh.Trimesh(**mesh_kwargs)
        else:
            model = trimesh.PointCloud(**mesh_kwargs)

        return model

    except Exception as e:
        print(f"Error creating model from arrays: {e}")
        return None


def _merge_static_geoms(data: 'trimesh.Scene', entries: List[Tuple[str, np.ndarray]]) -> trimesh.Trimesh:
    """
    Bake each node's transform into its vertices and concatenate geometries that share a
    material into a single Trimesh, to allow the BVH to do its job.
    """

    verts, faces, uv = [], [], []
    material = None
    offset = 0

    for geom_name, node_transform in entries:
        g = data.geometry[geom_name]

        v = np.c_[g.vertices, np.ones(len(g.vertices))] @ node_transform.T
        verts.append(v[:, :3])
        faces.append(np.asarray(g.faces) + offset)
        offset += len(g.vertices)

        g_uv = getattr(g.visual, 'uv', None)
        uv.append(g_uv if g_uv is not None else np.zeros((len(g.vertices), 2)))

        if material is None:
            material = g.visual.material

    merged = trimesh.Trimesh(vertices=np.concatenate(verts), faces=np.concatenate(faces), process=False)
    merged.visual = trimesh.visual.TextureVisuals(uv=np.concatenate(uv), material=material)
    return merged


def _up_axis_rotation(up_axis: str) -> glm.mat4:

    has_sign = up_axis[:1] in ('+', '-')
    key = (up_axis[1:] if has_sign else up_axis).lower()
    src_up = {'x': WORLD_RIGHT, 'y': WORLD_UP, 'z': WORLD_BACKWARD}.get(key)

    if src_up is None:
        raise ValueError(f"Unsupported up_axis: '{up_axis}'. Expected one of x, -x, y, -y, z, -z.")

    if up_axis.startswith('-'):
        src_up = -src_up

    d = glm.dot(src_up, WORLD_UP)
    if d > 0.9999999:
        return glm.mat4(1.0)  # Already Y-up

    if d < -0.9999999:
        # 180 flip: any axis perpendicular to src_up works
        perp = glm.cross(src_up, glm.vec3(1.0, 0.0, 0.0))
        if glm.length(perp) < 1e-6:
            perp = glm.cross(src_up, glm.vec3(0.0, 0.0, 1.0))
        return glm.mat4_cast(glm.angleAxis(glm.radians(180.0), glm.normalize(perp)))

    axis = glm.normalize(glm.cross(src_up, WORLD_UP))
    angle = glm.acos(glm.clamp(d, -1.0, 1.0))

    return glm.mat4_cast(glm.angleAxis(angle, axis))

##

class MaterialData:
    """
    Material properties for rendering (colours, specular, etc.)
    """
    def __init__(self):
        self.base_color = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.specular = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)  # w = shininess
        self.emission = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.alpha_cutoff = 0.0  # <= 0 means opaque, > 0 means discard texels below this


class Asset:
    """
    Base container for a renderable asset (mesh or point cloud).
    """

    asset_type: Optional['AssetType'] = None   # set per subclass

    def __init__(self, name: str):
        self.id = id(self)
        self.name = name
        self.material: 'MaterialData' = MaterialData()

        self._texture_path: Optional['Path'] = None  # source path for lazy loading
        self._texture_image: Optional['Image'] = None  # cached image
        self._texture_src_id: Optional[int] = None  # identity of the shared source image for GPU dedup
        self.is_srgb = True

        self._material_rev: int = 0
        self._texture_rev: int = 0
        self._geometry_rev: int = 0

    def touch_material(self) -> None:
        """Mark material (base colour/specular/emission) as changed."""
        self._material_rev += 1

    def touch_texture(self) -> None:
        """Mark the texture image as changed."""
        self._texture_rev += 1

    def touch_geometry(self) -> None:
        """Mark vertices/points as changed (triggers a BLAS refit or rebuild)."""
        self._geometry_rev += 1

    @property
    def material_revision(self) -> int:
        return self._material_rev

    @property
    def texture_revision(self) -> int:
        return self._texture_rev

    @property
    def geometry_revision(self) -> int:
        return self._geometry_rev

    @property
    def vertices(self) -> Optional[np.ndarray]:
        return self._vertices

    # Geometry summary (overridden by the two child classes)

    @property
    def nb_triangles(self) -> int:
        return 0

    @property
    def nb_points(self) -> int:
        return 0

    @property
    def bounds(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Min/max XYZ in local/object space."""
        return None

    def _geom_summary(self) -> str:
        return 'empty'

    def __repr__(self):
        return (f"<{self.__class__.__name__} '{self.name}' | {self._geom_summary()} | "
                f"{'textured' if self.has_texture else 'untextured'}>")

    @vertices.setter
    def vertices(self, verts: Optional[np.ndarray]) -> None:
        self._vertices = np.ascontiguousarray(verts, dtype=np.float32) if verts is not None else None

    @property
    def indices(self) -> Optional[np.ndarray]:
        return self._indices

    @indices.setter
    def indices(self, indices: Optional[np.ndarray]) -> None:
        self._indices = np.ascontiguousarray(indices, dtype=np.uint32) if indices is not None else None

    # Shared properties

    @property
    def texture_path(self) -> Optional['Path']:
        return self._texture_path

    @property
    def texture_image(self) -> Optional['Image']:
        """
        Returns the texture as a PIL Image (lazily).
        Or None if no texture available.
        """
        if self._texture_image is not None:
            return self._texture_image

        if self._texture_path is not None:
            try:
                self._texture_image = Image.open(self._texture_path).convert("RGBA")
                return self._texture_image
            except Exception as e:
                print(f"Warning: Failed to load texture '{self._texture_path}' for asset '{self.name}': {e}")
                return None

        return None

    @property
    def has_texture(self) -> bool:
        """Returns True if this asset has a texture (path or image)."""
        return self._texture_image is not None or self._texture_path is not None

    @property
    def texture_key(self) -> Optional[Union[str, int]]:
        """
        Stable identity for GPU texture dedup: assets sharing the same key share one
        texture-array layer.
        """
        if self._texture_path is not None:
            return str(self._texture_path)
        return self._texture_src_id

    def set_material(self,
            base_color: Optional[ArrayLike] = None,
            specular: Optional[ArrayLike] = None,
            emission: Optional[ArrayLike] = None
        ) -> None:
        """
        Update material fields.
        """

        if base_color is not None:
            self.material.base_color = np.asarray(base_color, dtype=np.float32)

        if specular is not None:
            self.material.specular = np.asarray(specular, dtype=np.float32)

        if emission is not None:
            self.material.emission = np.asarray(emission, dtype=np.float32)

        self.touch_material()

    def set_texture(self, source: Optional[Union[Path, str, Image, np.ndarray]], sRGB: bool = True):
        """
        Sets the texture from various sources. None to clear.

        source:
            - Path or str: Path to texture file (will be lazy-loaded)
            - PIL Image: Used directly
            - numpy array: Converted to PIL Image
            - None: Clears any existing texture
        """

        # Clear existing
        self._texture_path = None
        self._texture_image = None
        self._texture_src_id = None
        self.touch_texture()

        if source is None:
            return

        if isinstance(source, (Path, str)):
            self._texture_path = resolve_path(source)
        elif isinstance(source, Image.Image):
            self._texture_image = source.convert('RGBA')
            self._texture_src_id = id(source)
        elif isinstance(source, np.ndarray):
            try:
                self._texture_image = Image.fromarray(source).convert('RGBA')
            except Exception as e:
                print(f"Warning: Failed to convert array to image for '{self.name}': {e}")
        else:
            print(f"Warning: Unrecognised texture source {type(source).__name__} for '{self.name}'")

        self.is_srgb = sRGB

    @staticmethod
    def _resolve_texture_image(texture: Union[np.ndarray, 'Image', 'ImageFile']):

        if isinstance(texture, Image.Image):
            return texture.convert('RGBA')

        if isinstance(texture, (str, Path)):
            try:
                return Image.open(resolve_path(texture)).convert('RGBA')
            except Exception:
                return None

        if isinstance(texture, np.ndarray):
            try:
                return Image.fromarray(texture).convert('RGBA')
            except Exception:
                return None

        return None

    # Factory methods

    @classmethod
    def from_trimesh(cls,
            name: str,
            tm: trimesh.Trimesh | trimesh.PointCloud | trimesh.Geometry,
            radii: Optional[ArrayLike] = None,
            extract_texture: bool = True,
            texture_cache: Optional[Dict[int, 'Image']] = None
        ) -> 'Asset':

        if tm.is_empty:
            raise ValueError(f"Geometry is empty for asset '{name}'.")

        if isinstance(tm, trimesh.Trimesh) and tm.faces is not None and len(tm.faces) > 0:
            a = MeshAsset(name)
            a._setup(tm, extract_texture, texture_cache)

            if radii is not None:
                print(f"Asset '{name}': Parameter 'radii' has no effect on mesh assets. Ignored.")

        elif isinstance(tm, trimesh.PointCloud) and tm.vertices is not None:
            a = PointsAsset(name)
            a._setup(tm, radii)

        # TODO: elif trimesh.Geometry ??

        else:
            raise ValueError(f"No valid geometry found for asset '{name}'.")

        return a

    @classmethod
    def from_file(cls,
            name: str,
            file_path: Union[Path, str],
            texture: Optional[Union[Path, str, Image, np.ndarray]] = None,
            radii: Optional[Union[float, ArrayLike]] = None,
            sRGB: bool = True
        ) -> 'Asset':
        """
        Creates an Asset by loading a 3D model from a file.
        """

        resolved_path = resolve_path(file_path)
        model = trimesh.load(resolved_path)

        if model is None:
            raise ValueError(f'Failed to load 3D model from {file_path}')

        if isinstance(model, trimesh.Scene):
            print(f"Info: '{file_path}' has multiple meshes. Merging into '{name}'.")
            model = model.dump(concatenate=True)

            if not isinstance(model, (trimesh.Trimesh, trimesh.PointCloud)):
                raise ValueError(f'Failed to extract geometry from scene {file_path}')

        asset = cls.from_trimesh(name, model, radii=radii, extract_texture=texture is None)
        if texture is not None:
            asset.set_texture(texture)

        asset.is_srgb = sRGB
        print(f'Created {asset!r} from {file_path}')

        return asset

    @classmethod
    def from_arrays(cls,
            name: str,
            vertices: np.ndarray,
            faces: Optional[np.ndarray] = None,
            normals: Optional[np.ndarray] = None,
            vertex_colors: Optional[np.ndarray] = None,
            uv_coords: Optional[np.ndarray] = None,
            texture: Optional[Union[Path, str, Image.Image, np.ndarray]] = None,
            color: Optional[ArrayLike] = None,
            sRGB: bool = True,
            radii: Optional[Union[float, ArrayLike]] = None
        ) -> 'Asset':
        """
        Creates an Asset from numpy arrays.
        """

        tex_img = cls._resolve_texture_image(texture) if (texture is not None and uv_coords is not None) else None

        model = trimesh_from_arrays(vertices=vertices,
                                    faces=faces,
                                    normals=normals,
                                    vertex_colors=vertex_colors,
                                    uv_coords=uv_coords,
                                    texture_image=tex_img)
        if model is None:
            raise ValueError('Failed to create geometry from arrays.')

        asset = cls.from_trimesh(name, model, radii=radii, extract_texture=False)

        if texture is not None:
            asset.set_texture(texture)

        if color is not None:
            c = np.asarray(color, dtype=np.float32)
            asset.set_material(base_color=np.r_[c, 1.0] if c.size == 3 else c)

        asset.is_srgb = sRGB

        print(f'Created {asset!r} from arrays')
        return asset


class MeshAsset(Asset):
    """
    Triangle mesh asset.
    """

    asset_type = AssetType.Mesh

    def __init__(self, name):
        super().__init__(name)

        self._vertices4: Optional[np.ndarray] = None  # (V, 4), BVH-owned
        self._uv: Optional[np.ndarray] = None  # (V, 2)
        self._indices: Optional[np.ndarray] = None  # (T, 3) uint32

    @property
    def vertices4(self) -> Optional[np.ndarray]:
        return self._vertices4

    @property
    def vertices(self) -> Optional[np.ndarray]:
        """(V, 3) xyz view into vertices4. If mutated in place, touch_geometry() must be called."""
        return None if self._vertices4 is None else self._vertices4[:, :3]

    @vertices.setter
    def vertices(self, xyz):
        if xyz is None:
            self._vertices4 = None
            return

        xyz = np.asarray(xyz, dtype=np.float32)
        # reuse the buffer when count is unchanged so the BVH's reference stays valid
        if self._vertices4 is None or len(self._vertices4) != len(xyz):
            self._vertices4 = np.zeros((len(xyz), 4), dtype=np.float32)

        self._vertices4[:, :3] = xyz[:, :3]

    @property
    def uv(self) -> Optional[np.ndarray]:
        return self._uv

    @uv.setter
    def uv(self, uv):
        self._uv = np.ascontiguousarray(uv, dtype=np.float32) if uv is not None else None

    @property
    def indices(self) -> Optional[np.ndarray]:
        return self._indices

    @indices.setter
    def indices(self, idx):
        self._indices = np.ascontiguousarray(idx, dtype=np.uint32) if idx is not None else None

    @property
    def nb_triangles(self) -> int:
        return 0 if self._indices is None else len(self._indices)

    @property
    def bounds(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self._vertices4 is None or len(self._vertices4) == 0:
            return None
        xyz = self._vertices4[:, :3]
        return xyz.min(axis=0), xyz.max(axis=0)

    def _geom_summary(self) -> str:
        nb_tris = pretty_size(self.nb_triangles)
        nb_vert = 0 if self._vertices4 is None else pretty_size(len(self._vertices4))
        return f"{nb_tris} tris / {nb_vert} verts"

    def shading_vertices(self) -> np.ndarray:
        """(V, 5) [x, y, z, u, v] for the GPU vertex SSBO (assembled on demand)."""
        v = self._vertices4[:, :3]
        uv = self._uv if self._uv is not None else np.zeros((len(v), 2), dtype=np.float32)
        return np.concatenate((v, uv), axis=1)

    def _setup(self, tm: trimesh.Trimesh, extract_texture: bool, texture_cache: Optional[Dict[int, 'Image']] = None):

        verts3 = tm.vertices.astype(np.float32)
        self.vertices = verts3
        self.indices = tm.faces

        uvs = np.zeros((len(verts3), 2), dtype=np.float32)
        if getattr(tm.visual, 'uv', None) is not None:
            if tm.visual.uv.shape[0] == len(verts3):
                uvs = tm.visual.uv.astype(np.float32)
            else:
                print(f"Warning: UV count mismatch in '{self.name}', zeroing UVs.")

        self.uv = uvs

        mat = getattr(tm.visual, 'material', None)
        if mat is not None:

            alpha_mode = getattr(mat, 'alphaMode', None)
            if alpha_mode in ('MASK', 'BLEND'):
                self.material.alpha_cutoff = float(getattr(mat, 'alphaCutoff', None) or 0.5)    # No alpha blending (yet?) -> hard cutoff

            if not hasattr(mat, 'image') and hasattr(mat, 'to_simple'):
                mat = mat.to_simple()

            if getattr(mat, 'main_color', None) is not None:
                self.material.base_color = (mat.main_color / 255.0).astype(np.float32)

            if getattr(mat, 'specular', None) is not None:
                spec = np.array(mat.specular, dtype=np.float32)

                if spec.max() > 1.0:
                    spec /= 255.0

                shine = getattr(mat, 'shininess', 0.0)
                self.material.specular = np.array([spec[0], spec[1], spec[2], shine], dtype=np.float32)

            if extract_texture and not self.has_texture and getattr(mat, 'image', None) is not None:
                img_id = id(mat.image)  # dedupe key shared by all assets using this material

                cached = texture_cache.get(img_id) if texture_cache is not None else None
                if cached is None:
                    cached = mat.image.convert("RGBA")
                    if texture_cache is not None:
                        texture_cache[img_id] = cached

                self._texture_image = cached
                self._texture_src_id = img_id


class PointsAsset(Asset):
    """
    Point cloud asset.
    """

    asset_type = AssetType.Points

    def __init__(self, name):
        super().__init__(name)
        self._points = self._radii = self._normals = self._colors = None

    @property
    def points(self):
        return self._points

    @points.setter
    def points(self, p):
        self._points = np.ascontiguousarray(p, dtype=np.float32) if p is not None else None

    @property
    def radii(self):
        return self._radii

    @radii.setter
    def radii(self, r):
        self._radii = np.ascontiguousarray(r, dtype=np.float32) if r is not None else None

    @property
    def normals(self):
        return self._normals

    @normals.setter
    def normals(self, n):
        self._normals = np.ascontiguousarray(n, dtype=np.float32) if n is not None else None

    @property
    def colors(self):
        return self._colors

    @colors.setter
    def colors(self, c):
        self._colors = np.ascontiguousarray(c, dtype=np.float32) if c is not None else None

    @property
    def nb_points(self) -> int:
        return 0 if self._points is None else len(self._points)

    @property
    def bounds(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self._points is None or len(self._points) == 0:
            return None

        pad = float(self._radii.max()) if self._radii is not None and len(self._radii) else 0.0

        return self._points.min(axis=0) - pad, self._points.max(axis=0) + pad

    def _geom_summary(self) -> str:
        return f"{pretty_size(self.nb_points)} points"

    def packed_points(self) -> np.ndarray:
        """(P, 12) [pos(3), radius, normal(3), colour(3), pad(2)] for the GPU points SSBO."""
        packed = np.zeros((self.nb_points, 12), dtype=np.float32)
        packed[:, 0:3] = self._points
        packed[:, 3] = self._radii
        packed[:, 4:7] = self._normals
        packed[:, 7:10] = self._colors
        return packed

    def _setup(self, tm: trimesh.PointCloud, radii: Optional[ArrayLike]):

        self.points = tm.vertices.astype(np.float32)
        n = self.nb_points

        vc = getattr(tm.visual, 'vertex_colors', None)

        if vc is not None and vc.shape[0] == n:
            self.colors = (vc[:, :3] / 255.0) if vc.dtype == np.uint8 else vc[:, :3]
        else:
            self.colors = np.ones((n, 3), dtype=np.float32)

        nm = getattr(tm, 'vertex_normals', None)
        self.normals = nm if (nm is not None and nm.shape[0] == n) else np.zeros((n, 3), dtype=np.float32)

        if isinstance(radii, (float, int)):
            self.radii = np.full(n, radii, dtype=np.float32)

        elif radii is not None:
            self.radii = np.asarray(radii, dtype=np.float32)
            if len(self._radii) != n:
                raise ValueError("Radii count must match point count.")
        else:
            # radii estimation
            if n > 1:
                try:
                    from scipy.spatial import cKDTree
                    print(f"Info: Estimating radii for point cloud '{self.name}'...")

                    tree = cKDTree(self._points)

                    k = min(n, 6)
                    distances, _ = tree.query(self._points, k=k)

                    if k > 1:
                        meidan_dist = np.median(distances[:, 1:], axis=1)

                        # 0.5 = just touch, 0.6 = lil overlap to close gaps
                        est_radii = (meidan_dist * 0.6).astype(np.float32)

                        # Handle duplicate points
                        valid_mask = est_radii > 1e-6
                        if np.any(valid_mask):
                            # Replace 0.0 with the median radius
                            fallback_r = np.median(est_radii[valid_mask])
                            est_radii[~valid_mask] = fallback_r
                        else:
                            est_radii = np.full(n, 0.05, dtype=np.float32)

                        self.radii = est_radii
                    else:
                        self.radii = np.full(n, 0.05, dtype=np.float32)

                except:
                    print('Warning: radii estimation failed. Falling back to 0.05.')
                    self.radii = np.full(n, 0.05, dtype=np.float32)
            else:
                self.radii = np.full(n, 0.05, dtype=np.float32)


class Instance(TransformMixin):
    """
    Logical instance of an Asset in the scene (renderer-agnostic).
    """

    _visible_rev: int = 0  # bumped on visibility change

    def __init__(self,
                 asset: Asset,
                 transform: Optional[Union[glm.mat4, ArrayLike]] = None,
                 dynamic: bool = False,
                 visible: bool = True,
                 **kwargs):

        self.id = id(self)
        self.asset = asset
        self.dynamic = dynamic
        self._visible = visible
        self.properties = kwargs

        if transform is None:
            self.transform = glm.mat4(1.0)
        else:
            t_np = np.asarray(transform, dtype=np.float32)
            if t_np.shape == (4, 4):
                self.transform = glm.mat4(t_np)
            elif t_np.shape == (3,):
                self.transform = glm.translate(glm.mat4(1.0), glm.vec3(t_np))
            else:
                raise ValueError(
                    f'Unsupported shape for transform: {t_np.shape}. '
                    'Expected a (4, 4) matrix or a (3,) position vector.')

    def __repr__(self):
        flags = [f for f, on in (('dynamic', self.dynamic), ('hidden', not self._visible)) if on]
        return f"<Instance of '{self.asset.name}'{(' | ' + ', '.join(flags)) if flags else ''}>"

    @property
    def visibility_revision(self) -> int:
        return self._visible_rev

    @property
    def visible(self) -> bool:
        """Whether this instance is tested in ray intersection (GPU render and CPU collision)."""
        return self._visible

    @visible.setter
    def visible(self, value: bool):
        value = bool(value)
        if value != self._visible:
            self._visible = value
            self._visible_rev += 1

    is_visible = visible


class InstanceGroup(list):
    """
    A list of Instances with bulk transform helpers, so a batch
    of instances can be treated as one rigid group.
    """

    @property
    def bounds(self) -> Optional[Tuple[glm.vec3, glm.vec3]]:
        """
        Min/max XYZ in world-space for the whole group.
        """
        lo = hi = None

        for inst in self:
            local = inst.asset.bounds
            if local is None:
                continue

            lmin, lmax = local
            for corner in itertools.product((lmin[0], lmax[0]), (lmin[1], lmax[1]), (lmin[2], lmax[2])):
                world = glm.vec3(inst.transform * glm.vec4(*corner, 1.0))
                lo = world if lo is None else glm.min(lo, world)
                hi = world if hi is None else glm.max(hi, world)

        return None if lo is None else (lo, hi)

    @property
    def center(self) -> glm.vec3:
        b = self.bounds
        return glm.vec3(0.0) if b is None else (b[0] + b[1]) * 0.5

    @property
    def extent(self) -> glm.vec3:
        b = self.bounds
        return glm.vec3(0.0) if b is None else (b[1] - b[0])

    def translate(self, vec: Union[glm.vec3, ArrayLike]) -> 'InstanceGroup':
        """Shift every instance by the same world-space vector."""
        for inst in self:
            inst.translate(vec)
        return self

    def rescale(self, factor: Union[float, glm.vec3, ArrayLike]) -> 'InstanceGroup':
        """Scale every instance and its position relative to the group's center by a factor."""
        center = self.center
        factor_v = glm.vec3(factor)

        for inst in self:
            inst.position = center + (inst.position - center) * factor_v
            inst.rescale(factor)
        return self

    def rotate_axis(self, angle: float, axis: Union[str, glm.vec3, ArrayLike], degrees: bool = True) -> 'InstanceGroup':
        """Rotate the whole group as a rigid body around a world-space axis, through its center."""
        center = self.center
        rotation_axis = resolve_axis(axis)
        a = glm.radians(angle) if degrees else angle
        R = glm.mat4_cast(glm.angleAxis(a, rotation_axis))

        for inst in self:
            offset = inst.position - center
            inst.position = center + glm.vec3(R * glm.vec4(offset, 0.0))
            inst.rotate_axis(angle, axis, degrees=degrees)
        return self

    def recenter(self, target: Union[glm.vec3, ArrayLike] = (0.0, 0.0, 0.0)) -> 'InstanceGroup':
        """Shift the whole group so its combined center lands on target."""
        delta = glm.vec3(target) - self.center
        return self.translate(delta)

    def fit_to_size(self, target_size: float) -> 'InstanceGroup':
        """
        Uniformly scales the group about its center so its largest dimension equals target_size,
        in world units.
        """
        extent = self.extent
        largest = max(extent.x, extent.y, extent.z)
        if largest < 1e-9:
            return self
        return self.rescale(target_size / largest)


class Sky:
    def __init__(self,
            texture_path: str | Path = 'assets/textures/sky.exr',
            max_height: int = 2048,
            scale: float = 1.0,
            vfov: Optional[float] = None,
            fill: str = 'black'
        ):

        from rhabdoforge.engine.context import get_context
        get_context()

        self._texture_path = resolve_path(texture_path)
        data = load_exr_equirect(self._texture_path, max_height=max_height, scale=scale, vfov=vfov, fill=fill)
        self.sh_coeffs = sh_irradiance(data)

        h, w = data.shape[:2]

        texture_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, texture_id)

        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB16F, w, h, 0, GL_RGB, GL_FLOAT, data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)  # wrap azimuth
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)  # clamp poles
        glBindTexture(GL_TEXTURE_2D, 0)

        self.texture_id = texture_id

    def __repr__(self):
        return f"<Sky '{self._texture_path.name}'>"


class Scene:
    """
    The logical scene representation. A simple container for assets and instances.
    """

    def __init__(self, background_color: Sequence[float] = (0.0, 0.0, 0.0), sky_texture: Optional[str | Path] = None):

        self.background_color = background_color
        self._sky: Optional['Sky'] = None

        self._assets: Dict[str, 'Asset'] = {}

        self._dynamic_instances: Set['Instance'] = set()
        self._mesh_instances: Set['Instance'] = set()
        self._point_instances: Set['Instance'] = set()

        self._directional_lights: Set['DirectionalLight'] = set()
        self._point_lights: Set['PointLight'] = set()
        self._area_lights: Set['AreaLight'] = set()

        self._topology_rev: int = 0
        self._lights_rev: int = 0

        if sky_texture is not None:
            self.add_sky(sky_texture)
        else:
            default_sun = Sun(intensity=1.0, angular_size=0.05)
            default_sun.azimuth = 4.84
            default_sun.elevation = 39.75

            self._sun_ref = default_sun
            self.add_light(self._sun_ref)

    def __repr__(self):
        return (f"<Scene | {len(self._mesh_instances)} mesh + {len(self._point_instances)} point instances "
                f"| {len(self.assets)} assets | {len(self.lights)} lights"
                f"{f' | Sky={self._sky._texture_path.name}' if self._sky else ''}>")

    def touch_topology(self) -> None:
        self._topology_rev += 1

    def touch_lights(self) -> None:
        self._lights_rev += 1

    def add_instance(self,
        asset: Union['Asset', str],
        transform: Optional[Union[glm.mat4, ArrayLike]] = None,
        **kwargs
    ) -> 'Instance':

        if isinstance(asset, Asset):
            asset_obj = asset

            if asset_obj.name not in self.assets:
                print(f'Registered {asset_obj!r}.')
                self.assets[asset_obj.name] = asset_obj

            elif self.assets[asset_obj.name].id != asset_obj.id:
                raise ValueError(
                    f"An asset named '{asset_obj.name}' already exists but is a different object. "
                    "Asset names must be unique.")

        elif isinstance(asset, str):
            if asset not in self.assets:
                raise ValueError(
                    f"Asset with name '{asset}' not found. "
                    "You must add an instance of the asset object itself first to register it."
                )
            asset_obj = self.assets[asset]

        else:
            raise TypeError(
                f"Invalid type for asset. Expected BaseAsset or str, but got {type(asset).__name__}.")

        instance = Instance(asset_obj, transform, **kwargs)
        print(f'Added {instance!r}.')

        if asset_obj.asset_type == AssetType.Mesh:
            self._mesh_instances.add(instance)

        elif asset_obj.asset_type == AssetType.Points:
            self._point_instances.add(instance)

        if instance.dynamic:
            self._dynamic_instances.add(instance)

        self._topology_rev += 1

        return instance

    def add_light(self, light: 'Light'):
        if isinstance(light, DirectionalLight):
            self._directional_lights.add(light)
        elif isinstance(light, PointLight):
            self._point_lights.add(light)
        elif isinstance(light, AreaLight):
            self._area_lights.add(light)

        self._lights_rev += 1

    def add_sky(self,
        texture_path: str | Path,
        scale: float = 1.0, vfov:
        Optional[float] = None,
        sun: bool = True,
        fill: str = 'black'
    ):
        """
        Creates and loads a sky texture.

        Args:
            scale: radiance multiplier
            vfov: degrees, for cylindrical panoramas
            fill: to pad the poles of a cylinder, 'black' or 'edge' (repeat the top/bottom image rows)
            sun: add a sun disk + light extracted from the brightest pixels (False: sky only, no lights)
        """
        self._sky = Sky(texture_path, scale=scale, vfov=vfov, fill=fill)

        if self._sun_ref:

            self.remove_light(self._sun_ref)    # TODO: using _sun_ref is kinda crappy

            if not sun:
                self._sun_ref = None
                return

            azim, elev, col, intensity, ang_radius = get_exr_sun(self._sky._texture_path, vfov=vfov)
            # TODO: intensity is whack, must fix it
            sun = Sun(azimuth=azim, elevation=elev, intensity=1.0, angular_size=ang_radius, color=col)
            self._sun_ref = sun

            self.add_light(self._sun_ref)

    def remove_instance(self, instance: 'Instance', prune_asset: bool = False):
        self._mesh_instances.discard(instance)
        self._point_instances.discard(instance)
        self._dynamic_instances.discard(instance)

        if prune_asset:
            # Remove the asset from the registry if no remaining instances reference it
            asset = instance.asset
            still_used = any(
                inst.asset.id == asset.id
                for inst in self._mesh_instances | self._point_instances
            )
            if not still_used and asset.name in self.assets:
                del self.assets[asset.name]

        self._topology_rev += 1

    def remove_asset(self, asset: Union['Asset', str]):
        """
        Removes an asset and all of its instances from the scene.
        """
        if isinstance(asset, str):
            if asset not in self.assets:
                return
            asset_obj = self.assets[asset]
        elif isinstance(asset, Asset):
            asset_obj = asset
        else:
            raise TypeError(
                f"Expected Asset or str, got {type(asset).__name__}."
            )

        # Remove every instance that references this asset
        for pool in (self._mesh_instances, self._point_instances, self._dynamic_instances):
            pool -= {inst for inst in pool if inst.asset.id == asset_obj.id}

        self.assets.pop(asset_obj.name, None)
        self._topology_rev += 1

    def remove_light(self, light: 'Light'):
        if isinstance(light, DirectionalLight):
            self._directional_lights.discard(light)
        elif isinstance(light, PointLight):
            self._point_lights.discard(light)
        elif isinstance(light, AreaLight):
            self._area_lights.discard(light)

        self._lights_rev += 1

    def clear_sky(self):
        self._sky = None

    def clear_instances(self, prune_assets: bool = False):
        self._mesh_instances.clear()
        self._point_instances.clear()
        self._dynamic_instances.clear()

        if prune_assets:
            self.assets.clear()

        self._topology_rev += 1

    def clear_lights(self):
        self._directional_lights.clear()
        self._point_lights.clear()
        self._area_lights.clear()

        self._lights_rev += 1

    def load(self,
            file_path: Path | str,
            transform: Optional[Union[glm.mat4, ArrayLike]] = None,
            recenter: bool = True,
            target_size: Optional[float] = 10.0,
            up_axis: Optional[str] = None,
            **kwargs
        ) -> InstanceGroup:
        """
        Loads a file (obj, gltf, etc.) and creates Assets and Instances.
        """

        file_path = resolve_path(file_path)
        name_prefix = file_path.stem

        data = trimesh.load(file_path)

        if data is None:
            raise ValueError(f'Could not load model: {file_path}')

        new_instances = InstanceGroup()

        user_transform = glm.mat4(1.0)
        if transform is not None:
            transform_np = np.asarray(transform, dtype=np.float32)

            if transform_np.shape == (4, 4):
                user_transform = glm.mat4(transform_np)
            elif transform_np.shape == (3,):
                user_transform = glm.translate(glm.mat4(1.0), glm.vec3(transform_np))

        if up_axis is not None:
            user_transform = _up_axis_rotation(up_axis) * user_transform

        if isinstance(data, trimesh.Scene):
            # Multi-geometry file: one Instance per node, Assets deduped/shared by geometry name.
            # Nodes that have geometry used nowhere else and that won't move get batched *by material*

            texture_cache: Dict[int, 'Image'] = {}  # avoids re-decoding the same material image per asset

            inst_kwargs = {k: v for k, v in kwargs.items() if k != 'radii'}
            can_batch = not kwargs.get('dynamic', False)

            geom_names = [data.graph.get(n)[1] for n in data.graph.nodes_geometry]
            usage = Counter(geom_names)

            batches: Dict[int, List[Tuple[str, np.ndarray]]] = {}

            for node_name in data.graph.nodes_geometry:

                transform_in_file, geom_name = data.graph.get(node_name)
                geom_obj = data.geometry[geom_name]

                mat = getattr(geom_obj.visual, 'material', None)
                is_mesh = isinstance(geom_obj, trimesh.Trimesh) and geom_obj.faces is not None

                if can_batch and usage[geom_name] == 1 and is_mesh and mat is not None:
                    batches.setdefault(id(mat), []).append((geom_name, transform_in_file))
                    continue

                node_transform = glm.mat4(transform_in_file)
                final_transform = user_transform * node_transform

                asset_name = f"{name_prefix}_{geom_name}"

                if asset_name not in self.assets:
                    asset = Asset.from_trimesh(asset_name, geom_obj, radii=kwargs.get('radii'), extract_texture=True,
                                               texture_cache=texture_cache)
                    self.assets[asset_name] = asset

                inst = self.add_instance(self.assets[asset_name], transform=final_transform, **inst_kwargs)
                new_instances.append(inst)

            for i, entries in enumerate(batches.values()):
                asset_name = f'{name_prefix}_batch_{i}'

                if asset_name not in self.assets:
                    merged = _merge_static_geoms(data, entries)
                    asset = Asset.from_trimesh(asset_name, merged, extract_texture=True, texture_cache=texture_cache)
                    self.assets[asset_name] = asset

                inst = self.add_instance(self.assets[asset_name], transform=user_transform, **inst_kwargs)

                new_instances.append(inst)

        elif isinstance(data, (trimesh.Trimesh, trimesh.PointCloud)):
            # Single-geometry file

            asset_name = name_prefix

            if asset_name not in self.assets:
                asset = Asset.from_trimesh(asset_name, data, radii=kwargs.get('radii'), extract_texture=True)
                self.assets[asset_name] = asset

            inst = self.add_instance(self.assets[asset_name], transform=user_transform,
                                     **{k: v for k, v in kwargs.items() if k != 'radii'})
            new_instances.append(inst)

        else:
            print(f"Warning: Unsupported data type from '{file_path}': {type(data)}")

        if recenter:
            new_instances.recenter()

        if target_size is not None:
            new_instances.fit_to_size(target_size)

        return new_instances

    @property
    def assets(self) -> Dict[str, 'Asset']:
        return self._assets

    @property
    def instances(self) -> List['Instance']:
        """
        Returns a combined list of all instances.
        """
        return list(self._mesh_instances | self._point_instances)

    @property
    def mesh_instances(self) -> List['Instance']:
        return list(self._mesh_instances)

    @property
    def point_instances(self) -> List['Instance']:
        return list(self._point_instances)

    @property
    def dynamic_instances(self) -> List['Instance']:
        """
        Returns a list of all dynamic instances.
        """
        return list(self._dynamic_instances)

    @property
    def lights(self) -> List['Light']:
        return list(self._directional_lights | self._point_lights | self._area_lights)

    @property
    def directional_lights(self) -> List['DirectionalLight']:
        return list(self._directional_lights)

    @property
    def point_lights(self) -> List['PointLight']:
        return list(self._point_lights)

    @property
    def area_lights(self) -> List['AreaLight']:
        return list(self._area_lights)

    @property
    def sky(self):
        return self._sky

    @property
    def total_triangles(self) -> int:
        return sum(inst.asset.nb_triangles for inst in self._mesh_instances)

    @property
    def total_points(self) -> int:
        return sum(inst.asset.nb_points for inst in self._point_instances)

    @property
    def sun(self) -> Optional['Sun']:
        """
        Returns the first Sun found in the directional lights set.
        """
        return next((l for l in self._directional_lights if isinstance(l, Sun)), None)

    @sun.setter
    def sun(self, value: Optional['Sun']):
        """
        Replaces all current Sun instances in the directional lights set.
        """
        suns = [l for l in self._directional_lights if isinstance(l, Sun)]
        for s in suns:
            self._directional_lights.remove(s)
        if value is not None:
            self._directional_lights.add(value)

    def free(self):
        self.assets.clear()
        self.clear_instances()
        self.clear_lights()
