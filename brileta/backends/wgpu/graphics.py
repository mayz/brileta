"""WGPUGraphicsContext - Main entry point for WGPU rendering."""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import wgpu

from brileta import colors, config
from brileta.backends.glfw.window import GlfwWindow
from brileta.game.enums import BlendMode
from brileta.types import (
    ColorRGBf,
    InterpolationAlpha,
    Opacity,
    PixelCoord,
    PixelRect,
    SpriteUV,
    TileDimensions,
    TileDisplacement,
    ViewOffset,
    WorldTilePos,
    saturate,
)
from brileta.util.coordinates import (
    Rect,
)
from brileta.util.glyph_buffer import GlyphBuffer
from brileta.view.render.graphics import GraphicsContext

from .atlas_manager import WGPUAtlasManager
from .atmospheric_renderer import WGPUAtmosphericRenderer
from .glyph_renderer import WGPUGlyphRenderer
from .light_overlay_composer import WGPULightOverlayComposer
from .rain_renderer import WGPURainRenderer
from .resource_manager import WGPUResourceManager
from .screen_renderer import WGPUScreenRenderer
from .shader_manager import WGPUShaderManager
from .sprite_atlas import SpriteAtlas
from .textured_quad_renderer import WGPUTexturedQuadRenderer

if TYPE_CHECKING:
    from brileta.view.ui.cursor_manager import CursorManager

logger = logging.getLogger(__name__)

# Blend weights for CPU actor lighting: 70% multiplicative + 30% additive.
_LIGHT_MUL = 0.7
_LIGHT_ADD = 0.3
_SPRITE_ATLAS_FLAG = 2
_SPRITE_OUTLINE_FLAG = 4


def _apply_light_tint(
    base: tuple[float, float, float],
    light: ColorRGBf,
) -> tuple[float, float, float, float]:
    """Blend actor base color with light intensity for CPU lighting path.

    Uses a mix of multiplication (for shading) and addition (for color tint)
    so actors are visibly tinted by colored lights.
    """
    return (
        min(1.0, base[0] * light[0] * _LIGHT_MUL + light[0] * _LIGHT_ADD),
        min(1.0, base[1] * light[1] * _LIGHT_MUL + light[1] * _LIGHT_ADD),
        min(1.0, base[2] * light[2] * _LIGHT_MUL + light[2] * _LIGHT_ADD),
        1.0,
    )


def _normalize_tile_bg(tile_bg: colors.Color | None) -> ColorRGBf:
    """Clamp and normalize a 0-255 RGB tile background to 0.0-1.0."""
    if tile_bg is None:
        return (0.0, 0.0, 0.0)
    return (
        saturate(float(tile_bg[0]) / 255.0),
        saturate(float(tile_bg[1]) / 255.0),
        saturate(float(tile_bg[2]) / 255.0),
    )


@dataclass(frozen=True, slots=True)
class AtmosphericLayerState:
    """Per-frame snapshot of one atmospheric layer's parameters.

    Queued by set_atmospheric_layer() and consumed by finalize_present()
    to drive WGPUAtmosphericRenderer.render() calls.
    """

    viewport_offset: WorldTilePos
    viewport_size: tuple[int, int]
    map_size: tuple[int, int]
    sky_exposure_threshold: float
    sky_exposure_texture: wgpu.GPUTexture | None
    explored_texture: wgpu.GPUTexture | None
    visible_texture: wgpu.GPUTexture | None
    roof_surface_mask_buffer: np.ndarray | None
    noise_scale: float
    noise_threshold_low: float
    noise_threshold_high: float
    strength: float
    tint_color: colors.Color
    drift_offset: ViewOffset
    turbulence_offset: float
    turbulence_strength: float
    turbulence_scale: float
    blend_mode: str
    pixel_bounds: PixelRect
    affects_foreground: bool


@dataclass(frozen=True, slots=True)
class RainEffectState:
    """Per-frame snapshot of rain overlay parameters."""

    viewport_offset: WorldTilePos
    viewport_size: tuple[int, int]
    tile_dimensions: TileDimensions
    intensity: float
    angle: float
    drop_length: float
    advection: TileDisplacement
    drop_spacing: float
    stream_spacing: float
    rain_color: colors.Color
    rain_exclusion_mask_buffer: np.ndarray | None
    pixel_bounds: PixelRect


def _infer_compose_tile_dimensions(
    texture_width: int,
    texture_height: int,
    mask_width: int,
    mask_height: int,
) -> TileDimensions | None:
    """Infer per-tile pixel size from texture and mask dimensions.

    The compose pass maps output pixels back to tile coordinates. To keep that
    mapping robust across resize/reconfiguration, derive tile dimensions from
    the textures being composed rather than unrelated global state.
    """
    if mask_width <= 0 or mask_height <= 0:
        return None
    if texture_width <= 0 or texture_height <= 0:
        return None
    if texture_width % mask_width != 0 or texture_height % mask_height != 0:
        return None
    tile_width = texture_width // mask_width
    tile_height = texture_height // mask_height
    if tile_width <= 0 or tile_height <= 0:
        return None
    return (tile_width, tile_height)


class WGPUGraphicsContext(GraphicsContext):
    """WGPU graphics context implementation."""

    _CONTENT_SCALE_RELOCK_STABLE_SAMPLES = 4
    _PRESENT_FAILURE_LOG_INTERVAL = 120

    # Below this |dir_y| a sheared shadow quad collapses toward a zero-height
    # line, so we fall back to a thin horizontal "band" instead. Kept small so
    # the band only covers near-horizon shadows (which are already faded to
    # near-nothing); above it, the connected sheared silhouette is used so the
    # shadow stays attached to its caster. A larger value re-introduces a
    # visible pop where the shadow detaches from trees at low sun angles.
    _HORIZONTAL_SHADOW_DIR_Y_THRESHOLD = 0.05

    def __init__(self, window: GlfwWindow, *, _defer_init: bool = False) -> None:
        """Initialize WGPU graphics context.

        Args:
            window: The GLFW window to render to
            _defer_init: Internal parameter to defer initialization for testing
        """
        super().__init__()
        self.window = window
        self.vsync = config.VSYNC

        self.device: wgpu.GPUDevice | None = None
        self.queue: wgpu.GPUQueue | None = None
        self.wgpu_context: wgpu.GPUCanvasContext | None = None

        # Resource managers (initialized after device)
        self.resource_manager: WGPUResourceManager | None = None
        self.shader_manager: WGPUShaderManager | None = None

        # Atlas texture manager (initialized after resource manager).
        # The three texture attributes below are copied from the manager in
        # _initialize() so the rest of the class can access them directly.
        self._atlas_manager: WGPUAtlasManager | None = None
        self.atlas_texture: wgpu.GPUTexture | None = None
        self.outlined_atlas_texture: wgpu.GPUTexture | None = None
        self.blurred_atlas_texture: wgpu.GPUTexture | None = None

        # Screen renderer
        self.screen_renderer: WGPUScreenRenderer | None = None  # ty: ignore[incompatible-mutable-override]

        # Glyph renderer for off-screen rendering
        self.glyph_renderer: WGPUGlyphRenderer | None = None

        # Textured quad renderers share one implementation with pass-specific config.
        self.ui_renderer: WGPUTexturedQuadRenderer | None = None
        self.background_renderer: WGPUTexturedQuadRenderer | None = None
        self.effect_renderer: WGPUTexturedQuadRenderer | None = None
        self._radial_gradient_texture: wgpu.GPUTexture | None = None
        # Atmospheric renderer for cloud shadows and mist
        self.atmospheric_renderer: WGPUAtmosphericRenderer | None = None
        self.rain_renderer: WGPURainRenderer | None = None
        self.light_overlay_composer: WGPULightOverlayComposer | None = None
        # Queued atmospheric layers for this frame
        self._atmospheric_layers: list[AtmosphericLayerState] = []
        self._rain_state: RainEffectState | None = None
        self._gpu_actor_lighting_enabled = False

        # Dynamic sprite atlas for procedurally generated actor sprites.
        self._sprite_atlas: SpriteAtlas | None = None

        # Letterbox/viewport state
        self.letterbox_geometry: PixelRect | None = None

        # Reusable CPU buffer for WorldView (to avoid per-frame allocations)
        self._world_view_cpu_buffer: np.ndarray | None = None
        # Lock DPI/content scale at first successful detection so fullscreen
        # toggles on the same monitor keep a consistent visual scale.
        self._locked_content_scale: int | None = None
        self._pending_relock_content_scale: int | None = None
        self._pending_relock_content_scale_frames = 0
        self._last_window_size: tuple[int, int] | None = None
        self._last_framebuffer_size: tuple[int, int] | None = None
        self._present_failure_streak = 0

        # Initialize immediately unless deferred for testing
        if not _defer_init:
            self._initialize()

    def _initialize(self) -> None:
        """Initialize WGPU device and context."""
        # Create WGPU adapter and device first (required before getting context)
        # Note: This takes ~290ms due to GPU enumeration - unavoidable with WGPU.
        adapter = wgpu.gpu.request_adapter_sync(
            power_preference=wgpu.PowerPreference.high_performance
        )
        self.device = adapter.request_device_sync(
            required_features=[],
            required_limits={},
            label="brileta_main_device",
        )
        self.queue = self.device.queue

        # Create the initial rendering surface and context.
        if not self._recreate_surface_and_context():
            # This can happen if the window starts minimized.
            # The first call to update_dimensions will fix it.
            print("Warning: Window started with zero size. Deferring surface creation.")

        # Initialize resource managers (these only need to be created once)
        self.resource_manager = WGPUResourceManager(self.device, self.queue)
        self.shader_manager = WGPUShaderManager(self.device)

        # Define surface format for renderer initialization
        surface_format = wgpu.TextureFormat.bgra8unorm

        # Load atlas textures and prepare UV mapping
        self._atlas_manager = WGPUAtlasManager(self.resource_manager)
        self.atlas_texture = self._atlas_manager.atlas_texture
        self.outlined_atlas_texture = self._atlas_manager.outlined_atlas_texture
        self.blurred_atlas_texture = self._atlas_manager.blurred_atlas_texture
        self._native_tile_size = self._atlas_manager.native_tile_size
        self.uv_map = self._precalculate_uv_map()

        # Initialize all renderers
        # Note: First pipeline creation pays ~165ms for Metal shader compiler init.
        # This is unavoidable with current wgpu-py (no Metal Binary Archive support).
        self.screen_renderer = WGPUScreenRenderer(
            self.resource_manager,
            self.shader_manager,
            self.atlas_texture,
            self.blurred_atlas_texture,
            surface_format,
        )

        self.glyph_renderer = WGPUGlyphRenderer(
            self.resource_manager,
            self.shader_manager,
            self.atlas_texture,
            self._tile_dimensions,
            self.uv_map,
        )

        self.background_renderer = WGPUTexturedQuadRenderer(
            self.resource_manager,
            self.shader_manager,
            surface_format,
            max_quads=100,
            label="background",
        )
        self.effect_renderer = WGPUTexturedQuadRenderer(
            self.resource_manager,
            self.shader_manager,
            surface_format,
            max_quads=200,
            sampler=self.resource_manager.linear_sampler,
            label="effect",
        )
        self.ui_renderer = WGPUTexturedQuadRenderer(
            self.resource_manager,
            self.shader_manager,
            surface_format,
            max_quads=500,
            label="ui",
        )
        self._radial_gradient_texture = self._create_radial_gradient_texture(256)

        self.atmospheric_renderer = WGPUAtmosphericRenderer(
            self.resource_manager,
            self.shader_manager,
            surface_format,
        )
        self.rain_renderer = WGPURainRenderer(
            self.resource_manager,
            self.shader_manager,
            surface_format,
        )
        self.light_overlay_composer = WGPULightOverlayComposer(
            self.resource_manager,
            self.shader_manager,
        )

        # Set up dimensions and coordinate converter
        self.update_dimensions()

    def create_sprite_atlas(self, width: int, height: int) -> SpriteAtlas:
        """Create a new SpriteAtlas backed by this context's GPU resources.

        Args:
            width: Atlas texture width in pixels (should be power of two).
            height: Atlas texture height in pixels (should be power of two).

        Call this at map load time after pre-generating sprites.  The returned
        atlas manages its own GPU texture; call
        ``set_sprite_atlas_texture(atlas.texture)`` after populating it so
        the screen renderer can sample from it.
        """
        assert self.resource_manager is not None
        self._sprite_atlas = SpriteAtlas(self.resource_manager, width, height)
        return self._sprite_atlas

    @property
    def gpu_max_texture_dimension_2d(self) -> int:
        """The GPU's maximum 2D texture dimension, or 8192 as a safe fallback."""
        if self.device is not None:
            return int(self.device.limits.get("max-texture-dimension-2d", 8192))
        return 8192

    @property
    def sprite_atlas(self) -> SpriteAtlas | None:
        """The active SpriteAtlas, if one has been created."""
        return self._sprite_atlas

    def set_sprite_atlas_texture(self, texture: wgpu.GPUTexture | None) -> None:
        """Bind (or unbind) the sprite atlas texture for screen rendering."""
        if self.screen_renderer is not None:
            self.screen_renderer.set_sprite_atlas(texture)

    def set_sun_direction(self, sun_dx: float, sun_dy: float) -> None:
        """Set per-frame sun direction used by sprite directional highlighting."""
        if self.screen_renderer is not None:
            self.screen_renderer.set_sun_direction(sun_dx, sun_dy)

    def _recreate_surface_and_context(self) -> bool:
        """
        Creates (or recreates) the WGPU surface and rendering context.
        This is the core fix for the resize bug, ensuring a fresh surface
        is used instead of trying to reconfigure a stale one.

        Returns:
            bool: True if the surface was created successfully, False otherwise.
        """
        from .window_wrapper import create_wgpu_context

        # CRITICAL: Prevent configuring a zero-size surface, which is an error.
        # This happens when the window is minimized.
        width, height = self.window.get_framebuffer_size()
        if width == 0 or height == 0:
            return False  # Skip creation/recreation until we have a valid size

        # Create WGPU canvas context (surface) directly from our GLFW window.
        # We must set the physical size before configuring - without rendercanvas
        # managing the canvas lifecycle, this is our responsibility.
        self.wgpu_context = create_wgpu_context(self.window, vsync=self.vsync)
        self.wgpu_context.set_physical_size(width, height)

        # Configure the WGPU context
        assert self.device is not None
        surface_format = wgpu.TextureFormat.bgra8unorm
        self.wgpu_context.configure(
            device=self.device,
            format=surface_format,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
        )
        return True

    def set_noise_seed(self, seed: int) -> None:
        """Forward noise seed to the glyph renderer for sub-tile jitter."""
        if self.glyph_renderer is not None:
            self.glyph_renderer.set_noise_seed(seed)

    def set_noise_tile_offset(self, offset_x: int, offset_y: int) -> None:
        """Forward world-space tile offset for stable noise hashing."""
        if self.glyph_renderer is not None:
            self.glyph_renderer.set_noise_tile_offset(offset_x, offset_y)

    def render_glyph_buffer_to_texture(
        self,
        glyph_buffer: GlyphBuffer,
        buffer_override: wgpu.GPUBuffer | None = None,
        secondary_override: np.ndarray | None = None,
        cache_key_suffix: str = "",
    ) -> wgpu.GPUTexture:
        """Render GlyphBuffer to a WGPU texture."""
        if self.glyph_renderer is None or self.resource_manager is None:
            raise RuntimeError("Glyph renderer not initialized")

        # Handle case where no CPU buffer is provided (e.g., WorldView)
        if secondary_override is None:
            # This is the WorldView case. Reuse our internal buffer.
            from .glyph_renderer import TEXTURE_VERTEX_DTYPE

            max_vertices = glyph_buffer.width * glyph_buffer.height * 6

            # Check if our cached buffer is big enough, if not, recreate it.
            if (
                self._world_view_cpu_buffer is None
                or len(self._world_view_cpu_buffer) < max_vertices
            ):
                self._world_view_cpu_buffer = np.zeros(
                    max_vertices, dtype=TEXTURE_VERTEX_DTYPE
                )

            cpu_buffer_to_use = self._world_view_cpu_buffer
        else:
            # This is a UI Canvas case. Use the buffer it provided.
            cpu_buffer_to_use = secondary_override

        # Pass the chosen buffer and cache key to the renderer
        return self.glyph_renderer.render(
            glyph_buffer,
            cpu_buffer_to_use,
            buffer_override=buffer_override,
            cache_key_suffix=cache_key_suffix,
        )

    def draw_actor(
        self,
        char: str,
        color: colors.Color,
        screen_x: float,
        screen_y: float,
        light_intensity: ColorRGBf = (1.0, 1.0, 1.0),
        interpolation_alpha: InterpolationAlpha | None = None,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        world_pos: WorldTilePos | None = None,
        tile_bg: colors.Color | None = None,
    ) -> None:
        """Draw an actor character at sub-pixel screen coordinates."""
        if interpolation_alpha is None:
            interpolation_alpha = InterpolationAlpha(1.0)
        if self.screen_renderer is None or self.uv_map is None:
            return

        # Convert color to 0-1 range
        base_color = (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)

        use_gpu_actor_lighting = (
            self._gpu_actor_lighting_enabled and world_pos is not None
        )
        normalized_tile_bg = (
            _normalize_tile_bg(tile_bg) if use_gpu_actor_lighting else (0.0, 0.0, 0.0)
        )

        if use_gpu_actor_lighting:
            final_color = (base_color[0], base_color[1], base_color[2], 1.0)
        else:
            final_color = _apply_light_tint(base_color, light_intensity)
        uv_coords = self.uv_map[self._cp437_index_for_char(char)]

        # Use integer tile dimensions for consistent positioning
        tile_w, tile_h = self.tile_dimensions

        # Apply non-uniform scaling: scale dimensions and center on tile
        scaled_w = tile_w * scale_x
        scaled_h = tile_h * scale_y
        offset_x = (tile_w - scaled_w) / 2
        offset_y = (tile_h - scaled_h) / 2

        self.screen_renderer.add_quad(
            screen_x + offset_x,
            screen_y + offset_y,
            scaled_w,
            scaled_h,
            uv_coords,
            final_color,
            world_pos=(float(world_pos[0]), float(world_pos[1]))
            if world_pos is not None
            else None,
            actor_light_scale=saturate(float(light_intensity[0])),
            actor_lighting_enabled=use_gpu_actor_lighting,
            tile_bg=normalized_tile_bg,
        )

    def draw_sprite_smooth(
        self,
        sprite_uv: SpriteUV,
        color: colors.Color,
        screen_x: float,
        screen_y: float,
        light_intensity: ColorRGBf = (1.0, 1.0, 1.0),
        interpolation_alpha: InterpolationAlpha | None = None,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        ground_anchor_y: float = 1.0,
        world_pos: WorldTilePos | None = None,
        tile_bg: colors.Color | None = None,
    ) -> None:
        """Draw a sprite from the sprite atlas at sub-pixel screen coordinates.

        Follows the same lighting, scaling, and positioning logic as
        draw_actor() but reads from the sprite atlas texture
        (binding 4) instead of the CP437 glyph atlas.

        The *color* parameter tints the sampled texture via multiplication.
        For procedurally generated sprites with baked-in colors, pass white
        (255, 255, 255) so the original colors come through unchanged.

        *ground_anchor_y* sets where the sprite's bottom edge contacts the tile
        (0.0=tile top, 1.0=tile bottom). This keeps tree roots grounded when
        the sprite is scaled up.
        """
        if interpolation_alpha is None:
            interpolation_alpha = InterpolationAlpha(1.0)
        if self.screen_renderer is None:
            return

        # Convert color to 0-1 range.
        base_color = (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)

        use_gpu_actor_lighting = (
            self._gpu_actor_lighting_enabled and world_pos is not None
        )
        normalized_tile_bg = (
            _normalize_tile_bg(tile_bg) if use_gpu_actor_lighting else (0.0, 0.0, 0.0)
        )

        if use_gpu_actor_lighting:
            final_color = (base_color[0], base_color[1], base_color[2], 1.0)
        else:
            final_color = _apply_light_tint(base_color, light_intensity)

        uv_coords = (sprite_uv.u1, sprite_uv.v1, sprite_uv.u2, sprite_uv.v2)

        # Sprites are tile-sized at scale 1.0, matching the glyph path.
        tile_w, tile_h = self.tile_dimensions
        scaled_w = tile_w * scale_x
        scaled_h = tile_h * scale_y
        offset_x = (tile_w - scaled_w) / 2
        anchor_y = saturate(float(ground_anchor_y))
        offset_y = tile_h * anchor_y - scaled_h

        self.screen_renderer.add_quad(
            screen_x + offset_x,
            screen_y + offset_y,
            scaled_w,
            scaled_h,
            uv_coords,
            final_color,
            world_pos=(float(world_pos[0]), float(world_pos[1]))
            if world_pos is not None
            else None,
            actor_light_scale=saturate(float(light_intensity[0])),
            actor_lighting_enabled=use_gpu_actor_lighting,
            tile_bg=normalized_tile_bg,
            use_sprite_atlas=True,
        )

    def draw_sprite_smooth_batch(
        self,
        *,
        sprite_uvs: np.ndarray,
        actor_colors: np.ndarray,
        screen_x: np.ndarray,
        screen_y: np.ndarray,
        light_intensity: np.ndarray,
        scale_x: np.ndarray,
        scale_y: np.ndarray,
        ground_anchor_y: np.ndarray,
        world_pos: np.ndarray,
        tile_bg: np.ndarray,
    ) -> None:
        """Batch-draw multiple sprites from the sprite atlas.

        Vectorized version of :meth:`draw_sprite_smooth` for rendering many
        sprite actors in one call, avoiding per-actor Python overhead.

        Args:
            sprite_uvs: UV rects (u1, v1, u2, v2), shape (N, 4), float32.
            actor_colors: RGB colors 0-255, shape (N, 3), uint8 or int.
            screen_x, screen_y: Screen pixel positions, shape (N,).
            light_intensity: RGB light scale, shape (N, 3), float.
            scale_x, scale_y: Per-actor scale factors, shape (N,).
            ground_anchor_y: Sprite ground anchor, shape (N,).
            world_pos: World tile positions, shape (N, 2), int.
            tile_bg: Tile background RGB 0-255, shape (N, 3).
        """
        if self.screen_renderer is None:
            return
        n = len(screen_x)
        if n == 0:
            return

        tile_w, tile_h = self.tile_dimensions
        use_gpu = self._gpu_actor_lighting_enabled

        # Compute quad geometry.
        scaled_w = float(tile_w) * scale_x
        scaled_h = float(tile_h) * scale_y
        offset_x = (float(tile_w) - scaled_w) * 0.5
        anchor_y = np.clip(ground_anchor_y, 0.0, 1.0)
        offset_y = float(tile_h) * anchor_y - scaled_h

        quad_x = screen_x + offset_x
        quad_y = screen_y + offset_y

        # Compute final colors (N, 4) in float 0-1 range.
        base_r = actor_colors[:, 0].astype(np.float32) / 255.0
        base_g = actor_colors[:, 1].astype(np.float32) / 255.0
        base_b = actor_colors[:, 2].astype(np.float32) / 255.0

        if use_gpu:
            # GPU actor lighting: pass base color through, shader handles light.
            final_colors = np.column_stack(
                [base_r, base_g, base_b, np.ones(n, dtype=np.float32)]
            )
        else:
            # CPU lighting blend: base * light * 0.7 + light * 0.3
            lr = light_intensity[:, 0]
            lg = light_intensity[:, 1]
            lb = light_intensity[:, 2]
            final_colors = np.column_stack(
                [
                    np.minimum(1.0, base_r * lr * _LIGHT_MUL + lr * _LIGHT_ADD),
                    np.minimum(1.0, base_g * lg * _LIGHT_MUL + lg * _LIGHT_ADD),
                    np.minimum(1.0, base_b * lb * _LIGHT_MUL + lb * _LIGHT_ADD),
                    np.ones(n, dtype=np.float32),
                ]
            )

        # Flags: sprite_atlas bit (2) always set, actor_lighting bit (1) if GPU.
        flags_val = np.uint32(3 if use_gpu else 2)
        flags_arr = np.full(n, flags_val, dtype=np.uint32)

        # Light scale for shader.
        light_scale = np.clip(light_intensity[:, 0], 0.0, 1.0).astype(np.float32)

        # Normalize tile_bg to 0-1.
        if use_gpu:
            norm_tile_bg = np.clip(tile_bg.astype(np.float32) / 255.0, 0.0, 1.0)
        else:
            norm_tile_bg = np.zeros((n, 3), dtype=np.float32)

        # World positions as float.
        world_pos_f = world_pos.astype(np.float32)

        self.screen_renderer.add_quad_batch(
            quad_x.astype(np.float32),
            quad_y.astype(np.float32),
            scaled_w.astype(np.float32),
            scaled_h.astype(np.float32),
            sprite_uvs.astype(np.float32),
            final_colors.astype(np.float32),
            world_pos=world_pos_f,
            actor_light_scale=light_scale,
            flags=flags_arr,
            tile_bg=norm_tile_bg,
        )

    def draw_sprite_outline(
        self,
        sprite_uv: SpriteUV,
        screen_x: float,
        screen_y: float,
        color: colors.Color,
        alpha: Opacity,
        *,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        ground_anchor_y: float = 1.0,
    ) -> None:
        """Draw a white contour extracted from a sprite's alpha silhouette."""
        if self.screen_renderer is None:
            return

        tile_w, tile_h = self.tile_dimensions
        scaled_w = tile_w * scale_x
        scaled_h = tile_h * scale_y
        offset_x = (tile_w - scaled_w) / 2
        anchor_y = saturate(float(ground_anchor_y))
        offset_y = tile_h * anchor_y - scaled_h

        quad_x = np.array([screen_x + offset_x], dtype=np.float32)
        quad_y = np.array([screen_y + offset_y], dtype=np.float32)
        quad_w = np.array([scaled_w], dtype=np.float32)
        quad_h = np.array([scaled_h], dtype=np.float32)
        quad_uv = np.array(
            [(sprite_uv.u1, sprite_uv.v1, sprite_uv.u2, sprite_uv.v2)],
            dtype=np.float32,
        )
        quad_color = np.array(
            [
                (
                    color[0] / 255.0,
                    color[1] / 255.0,
                    color[2] / 255.0,
                    saturate(alpha),
                )
            ],
            dtype=np.float32,
        )
        quad_flags = np.array(
            [_SPRITE_ATLAS_FLAG | _SPRITE_OUTLINE_FLAG],
            dtype=np.uint32,
        )

        self.screen_renderer.add_quad_batch(
            quad_x,
            quad_y,
            quad_w,
            quad_h,
            quad_uv,
            quad_color,
            flags=quad_flags,
        )

    def set_actor_lighting_gpu_context(
        self,
        lightmap_texture: Any | None,
        viewport_origin: WorldTilePos | None,
    ) -> None:
        """Configure per-frame actor lighting context for GPU lightmap sampling."""
        if self.screen_renderer is None:
            self._gpu_actor_lighting_enabled = False
            return

        if (
            isinstance(lightmap_texture, wgpu.GPUTexture)
            and viewport_origin is not None
        ):
            self._gpu_actor_lighting_enabled = True
            self.screen_renderer.set_actor_lighting_context(
                lightmap_texture,
                viewport_origin,
            )
            return

        self._gpu_actor_lighting_enabled = False
        self.screen_renderer.set_actor_lighting_context(None, (0, 0))

    def draw_actor_shadow(
        self,
        char: str,
        screen_x: float,
        screen_y: float,
        shadow_dir_x: float,
        shadow_dir_y: float,
        shadow_length_pixels: float,
        shadow_alpha: float,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        fade_tip: bool = True,
    ) -> None:
        """Draw a projected glyph shadow as a stretched parallelogram."""
        if self.uv_map is None:
            return
        uv_coords = self.uv_map[self._cp437_index_for_char(char)]
        self._draw_shadow_with_uv(
            uv_coords=uv_coords,
            screen_x=screen_x,
            screen_y=screen_y,
            shadow_dir_x=shadow_dir_x,
            shadow_dir_y=shadow_dir_y,
            shadow_length_pixels=shadow_length_pixels,
            shadow_alpha=shadow_alpha,
            scale_x=scale_x,
            scale_y=scale_y,
            fade_tip=fade_tip,
            use_sprite_atlas=False,
        )

    def draw_sprite_shadow(
        self,
        sprite_uv: SpriteUV,
        screen_x: float,
        screen_y: float,
        shadow_dir_x: float,
        shadow_dir_y: float,
        shadow_length_pixels: float,
        shadow_alpha: float,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        ground_anchor_y: float = 1.0,
        fade_tip: bool = True,
    ) -> None:
        """Draw a projected shadow sampled from a sprite atlas silhouette."""
        self._draw_shadow_with_uv(
            uv_coords=(sprite_uv.u1, sprite_uv.v1, sprite_uv.u2, sprite_uv.v2),
            screen_x=screen_x,
            screen_y=screen_y,
            shadow_dir_x=shadow_dir_x,
            shadow_dir_y=shadow_dir_y,
            shadow_length_pixels=shadow_length_pixels,
            shadow_alpha=shadow_alpha,
            scale_x=scale_x,
            scale_y=scale_y,
            fade_tip=fade_tip,
            use_sprite_atlas=True,
            ground_anchor_y=ground_anchor_y,
        )

    def draw_sprite_shadow_batch(
        self,
        *,
        sprite_uvs: np.ndarray,
        screen_x: np.ndarray,
        screen_y: np.ndarray,
        shadow_dir_x: float,
        shadow_dir_y: float,
        shadow_length_pixels: np.ndarray,
        shadow_alpha: np.ndarray | float,
        scale_x: np.ndarray,
        scale_y: np.ndarray,
        ground_anchor_y: np.ndarray,
        fade_tip: bool = True,
    ) -> None:
        """Draw many sprite-silhouette shadows with vectorized geometry setup.

        The generated vertex data is intentionally pixel-identical to repeated
        scalar ``draw_sprite_shadow()`` calls; this method only batches the CPU
        projection math and vertex-buffer writes.
        """
        if self.screen_renderer is None:
            return

        count = len(sprite_uvs)
        if count <= 0:
            return

        direction_length = float(np.hypot(shadow_dir_x, shadow_dir_y))
        if direction_length <= 1e-6:
            return

        dir_x = shadow_dir_x / direction_length
        dir_y = shadow_dir_y / direction_length

        uv_rects = np.asarray(sprite_uvs, dtype=np.float64)
        screen_x_arr = np.asarray(screen_x, dtype=np.float64)
        screen_y_arr = np.asarray(screen_y, dtype=np.float64)
        length_arr = np.asarray(shadow_length_pixels, dtype=np.float64)
        scale_x_arr = np.asarray(scale_x, dtype=np.float64)
        scale_y_arr = np.asarray(scale_y, dtype=np.float64)
        anchor_arr = np.asarray(ground_anchor_y, dtype=np.float64)
        if isinstance(shadow_alpha, np.ndarray):
            alpha_arr = np.asarray(shadow_alpha, dtype=np.float64)
        else:
            alpha_scalar = float(np.asarray(shadow_alpha, dtype=np.float64))
            alpha_arr = np.full(count, alpha_scalar, dtype=np.float64)

        valid = (length_arr > 0.0) & (alpha_arr > 0.0)
        if not np.any(valid):
            return
        if not np.all(valid):
            uv_rects = uv_rects[valid]
            screen_x_arr = screen_x_arr[valid]
            screen_y_arr = screen_y_arr[valid]
            length_arr = length_arr[valid]
            scale_x_arr = scale_x_arr[valid]
            scale_y_arr = scale_y_arr[valid]
            anchor_arr = anchor_arr[valid]
            alpha_arr = alpha_arr[valid]

        tile_w, tile_h = self.tile_dimensions
        tile_w_f = float(tile_w)
        tile_h_f = float(tile_h)

        scaled_w = tile_w_f * scale_x_arr
        scaled_h = tile_h_f * scale_y_arr
        offset_x = (tile_w_f - scaled_w) / 2.0
        anchor_clamped = np.clip(anchor_arr, 0.0, 1.0)
        offset_y = tile_h_f * anchor_clamped - scaled_h

        glyph_x = screen_x_arr + offset_x
        glyph_y = screen_y_arr + offset_y

        clamped_alpha = np.clip(alpha_arr, 0.0, 1.0)
        base_colors = np.zeros((len(clamped_alpha), 4), dtype=np.float32)
        base_colors[:, 3] = clamped_alpha
        tip_colors = np.zeros((len(clamped_alpha), 4), dtype=np.float32)
        if not fade_tip:
            tip_colors[:, 3] = clamped_alpha

        corners = np.empty((len(clamped_alpha), 4, 2), dtype=np.float32)
        base_left = corners[:, 0]
        base_right = corners[:, 1]
        tip_left = corners[:, 2]
        tip_right = corners[:, 3]

        base_left[:, 0] = glyph_x
        base_left[:, 1] = glyph_y + scaled_h
        base_right[:, 0] = glyph_x + scaled_w
        base_right[:, 1] = glyph_y + scaled_h

        uv_batch = uv_rects.astype(np.float32, copy=True)
        vertex_colors: np.ndarray | None = None

        if abs(dir_y) < self._HORIZONTAL_SHADOW_DIR_Y_THRESHOLD:
            u1_raw = uv_batch[:, 0].copy()
            v1_raw = uv_batch[:, 1].copy()
            u2_raw = uv_batch[:, 2].copy()
            v2_raw = uv_batch[:, 3].copy()
            uv_batch[:, 0] = u2_raw
            uv_batch[:, 1] = v1_raw
            uv_batch[:, 2] = u1_raw
            uv_batch[:, 3] = v2_raw

            band_thickness = scaled_w * 0.5
            edge_overlap = scaled_w * 0.4
            band_bottom = glyph_y + scaled_h
            band_top = band_bottom - band_thickness

            if dir_x >= 0.0:
                near_x = glyph_x + scaled_w - edge_overlap
                far_x = near_x + length_arr
                base_left[:, 0] = near_x
                base_left[:, 1] = band_bottom
                base_right[:, 0] = far_x
                base_right[:, 1] = band_bottom
                tip_left[:, 0] = near_x
                tip_left[:, 1] = band_top
                tip_right[:, 0] = far_x
                tip_right[:, 1] = band_top
                vertex_colors = np.empty((len(clamped_alpha), 4, 4), dtype=np.float32)
                vertex_colors[:, 0] = base_colors
                vertex_colors[:, 1] = tip_colors
                vertex_colors[:, 2] = base_colors
                vertex_colors[:, 3] = tip_colors
            else:
                near_x = glyph_x + edge_overlap
                far_x = near_x - length_arr
                base_left[:, 0] = far_x
                base_left[:, 1] = band_bottom
                base_right[:, 0] = near_x
                base_right[:, 1] = band_bottom
                tip_left[:, 0] = far_x
                tip_left[:, 1] = band_top
                tip_right[:, 0] = near_x
                tip_right[:, 1] = band_top
                vertex_colors = np.empty((len(clamped_alpha), 4, 4), dtype=np.float32)
                vertex_colors[:, 0] = tip_colors
                vertex_colors[:, 1] = base_colors
                vertex_colors[:, 2] = tip_colors
                vertex_colors[:, 3] = base_colors
        else:
            tip_left[:, 0] = base_left[:, 0] + dir_x * length_arr
            tip_left[:, 1] = base_left[:, 1] + dir_y * length_arr
            tip_right[:, 0] = base_right[:, 0] + dir_x * length_arr
            tip_right[:, 1] = base_right[:, 1] + dir_y * length_arr

        flags = np.full(len(clamped_alpha), 2, dtype=np.uint32)
        self.screen_renderer.add_parallelogram_batch(
            corners=corners,
            uv_coords=uv_batch,
            base_colors=base_colors,
            tip_colors=tip_colors,
            flags=flags,
            vertex_colors=vertex_colors,
        )

    def _draw_shadow_with_uv(
        self,
        uv_coords: tuple[float, float, float, float],
        screen_x: float,
        screen_y: float,
        shadow_dir_x: float,
        shadow_dir_y: float,
        shadow_length_pixels: float,
        shadow_alpha: float,
        scale_x: float,
        scale_y: float,
        fade_tip: bool,
        *,
        use_sprite_atlas: bool,
        ground_anchor_y: float | None = None,
    ) -> None:
        """Draw a projected shadow quad using precomputed UV coordinates."""
        if self.screen_renderer is None:
            return
        if shadow_length_pixels <= 0.0 or shadow_alpha <= 0.0:
            return

        direction_length = float(np.hypot(shadow_dir_x, shadow_dir_y))
        if direction_length <= 1e-6:
            return

        dir_x = shadow_dir_x / direction_length
        dir_y = shadow_dir_y / direction_length

        tile_w, tile_h = self.tile_dimensions

        scaled_w = tile_w * scale_x
        scaled_h = tile_h * scale_y
        offset_x = (tile_w - scaled_w) / 2
        if ground_anchor_y is None:
            offset_y = (tile_h - scaled_h) / 2
        else:
            anchor_y = saturate(float(ground_anchor_y))
            offset_y = tile_h * anchor_y - scaled_h

        glyph_x = screen_x + offset_x
        glyph_y = screen_y + offset_y

        base_color = (0.0, 0.0, 0.0, saturate(shadow_alpha))
        tip_alpha = 0.0 if fade_tip else base_color[3]
        tip_color = (0.0, 0.0, 0.0, tip_alpha)

        # For vertical / diagonal shadows the base edge is the glyph's bottom
        # and the tip extends in the shadow direction.  The UV mapping in
        # add_parallelogram (left/right -> u, base/tip -> v) matches screen
        # orientation directly so the glyph texture appears upright.
        #
        # For horizontal shadows we arrange corners so that left/right still
        # correspond to screen-left/right (correct u mapping) and base/tip
        # correspond to screen-bottom/top (correct v mapping).  The alpha fade
        # runs near-to-far instead of bottom-to-top, so we pass explicit
        # per-vertex colours via vertex_colors.
        per_vertex_colors = None
        base_left = (glyph_x, glyph_y + scaled_h)
        base_right = (glyph_x + scaled_w, glyph_y + scaled_h)

        if abs(dir_y) < self._HORIZONTAL_SHADOW_DIR_Y_THRESHOLD:
            # Horizontal shadow: project from the glyph's side edge using a
            # subtle band anchored to the glyph's base. Keep the band thinner
            # than full glyph height and overlap slightly into the glyph so the
            # projected shadow visually stays connected to the caster.
            u1_raw, v1_raw, u2_raw, v2_raw = uv_coords
            uv_coords = (u2_raw, v1_raw, u1_raw, v2_raw)
            band_thickness = scaled_w * 0.5
            # Overlap farther into the glyph to bridge atlas padding/blur so
            # the visible shadow remains in contact with the visible glyph.
            edge_overlap = scaled_w * 0.4
            band_bottom = glyph_y + scaled_h
            band_top = band_bottom - band_thickness
            if dir_x >= 0.0:
                # Shadow extends rightward from the glyph's right edge.
                # Corners: left/right = screen x, base/tip = bottom/top.
                near_x = glyph_x + scaled_w - edge_overlap
                far_x = near_x + shadow_length_pixels
                base_left = (near_x, band_bottom)
                base_right = (
                    far_x,
                    band_bottom,
                )
                tip_left = (near_x, band_top)
                tip_right = (
                    far_x,
                    band_top,
                )
                # Alpha fade: left (near char) = opaque, right (far) = faded.
                per_vertex_colors = (base_color, tip_color, base_color, tip_color)
            else:
                # Shadow extends leftward from the glyph's left edge.
                near_x = glyph_x + edge_overlap
                far_x = near_x - shadow_length_pixels
                base_left = (far_x, band_bottom)
                base_right = (near_x, band_bottom)
                tip_left = (far_x, band_top)
                tip_right = (near_x, band_top)
                # Alpha fade: right (near char) = opaque, left (far) = faded.
                per_vertex_colors = (tip_color, base_color, tip_color, base_color)
        else:
            tip_left = (
                base_left[0] + dir_x * shadow_length_pixels,
                base_left[1] + dir_y * shadow_length_pixels,
            )
            tip_right = (
                base_right[0] + dir_x * shadow_length_pixels,
                base_right[1] + dir_y * shadow_length_pixels,
            )

        self.screen_renderer.add_parallelogram(
            (base_left, base_right, tip_left, tip_right),
            uv_coords,
            base_color,
            tip_color,
            vertex_colors=per_vertex_colors,
            use_sprite_atlas=use_sprite_atlas,
        )

    @contextmanager
    def shadow_pass(self) -> Generator[None]:
        """Bracket shadow geometry so the screen renderer can draw it separately."""
        if self.screen_renderer is not None:
            self.screen_renderer.mark_shadow_start()
        try:
            yield
        finally:
            if self.screen_renderer is not None:
                self.screen_renderer.mark_shadow_end()

    def draw_actor_outline(
        self,
        char: str,
        screen_x: float,
        screen_y: float,
        color: colors.Color,
        alpha: Opacity,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> None:
        """Draws an outlined glyph using the pre-generated outlined atlas.

        The outlined atlas contains white outlines which are tinted by the color
        parameter and rendered with the specified alpha for shimmer effects.
        """
        if (
            self.ui_renderer is None
            or self.uv_map is None
            or self.outlined_atlas_texture is None
        ):
            return

        # Convert color to 0-1 range with alpha
        final_color = (
            color[0] / 255.0,
            color[1] / 255.0,
            color[2] / 255.0,
            saturate(alpha),
        )

        uv_coords = self.uv_map[self._cp437_index_for_char(char)]
        u1, v1, u2, v2 = uv_coords
        tile_w, tile_h = self.tile_dimensions

        # Apply scaling and center on tile
        scaled_w = tile_w * scale_x
        scaled_h = tile_h * scale_y
        offset_x = (tile_w - scaled_w) / 2
        offset_y = (tile_h - scaled_h) / 2

        # Calculate final position
        x = screen_x + offset_x
        y = screen_y + offset_y

        # Create vertices for the outlined quad
        vertices = np.zeros(6, dtype=WGPUTexturedQuadRenderer.VERTEX_DTYPE)
        vertices[0] = ((x, y), (u1, v1), final_color)
        vertices[1] = ((x + scaled_w, y), (u2, v1), final_color)
        vertices[2] = ((x, y + scaled_h), (u1, v2), final_color)
        vertices[3] = ((x + scaled_w, y), (u2, v1), final_color)
        vertices[4] = ((x, y + scaled_h), (u1, v2), final_color)
        vertices[5] = ((x + scaled_w, y + scaled_h), (u2, v2), final_color)

        # Queue the outlined texture for batched rendering
        self.ui_renderer.add_textured_quad(self.outlined_atlas_texture, vertices)

    def get_display_scale_factor(self) -> tuple[float, float]:
        """Get display scale factor for high-DPI displays."""
        try:
            # Get the actual content scale from GLFW for high-DPI displays
            import glfw

            scale_x, scale_y = glfw.get_window_content_scale(self.window.glfw_window)
            return (scale_x, scale_y)
        except (AttributeError, TypeError, Exception):
            # Fallback for tests or when GLFW window is not available
            return (1.0, 1.0)

    def draw_mouse_cursor(self, cursor_manager: CursorManager) -> None:
        """Draw the mouse cursor."""
        if self.ui_renderer is None or self.resource_manager is None:
            return

        cursor_data = cursor_manager.cursors.get(cursor_manager.active_cursor_type)
        if not cursor_data:
            return

        # Create texture if not already cached
        if cursor_data.texture is None:
            # Convert numpy array to WGPU texture
            pixels = cursor_data.pixels
            height, width = pixels.shape[:2]
            cursor_data.texture = self.resource_manager.create_atlas_texture(
                width, height, pixels.tobytes(), "rgba8unorm"
            )

        texture = cursor_data.texture
        hotspot_x, hotspot_y = cursor_data.hotspot

        # Calculate position adjusted for hotspot with proper scaling
        scale_factor = 2  # Make cursor 2x tile size for visibility
        dest_x = cursor_manager.mouse_pixel_x - hotspot_x * scale_factor
        dest_y = cursor_manager.mouse_pixel_y - hotspot_y * scale_factor
        dest_w = texture.width * scale_factor
        dest_h = texture.height * scale_factor

        # Create vertices for the cursor quad
        vertices = np.zeros(6, dtype=WGPUTexturedQuadRenderer.VERTEX_DTYPE)
        u1, v1, u2, v2 = 0.0, 0.0, 1.0, 1.0  # Standard UV coordinates
        color_rgba = (1.0, 1.0, 1.0, 1.0)  # White color, no tint

        # Calculate quad corners
        px_x1, px_y1 = dest_x, dest_y
        px_x2, px_y2 = dest_x + dest_w, dest_y + dest_h

        # Create triangle vertices (2 triangles = 6 vertices)
        vertices[0] = ((px_x1, px_y1), (u1, v1), color_rgba)
        vertices[1] = ((px_x2, px_y1), (u2, v1), color_rgba)
        vertices[2] = ((px_x1, px_y2), (u1, v2), color_rgba)
        vertices[3] = ((px_x2, px_y1), (u2, v1), color_rgba)
        vertices[4] = ((px_x1, px_y2), (u1, v2), color_rgba)
        vertices[5] = ((px_x2, px_y2), (u2, v2), color_rgba)

        # Queue the cursor for batched rendering
        self.ui_renderer.add_textured_quad(texture, vertices)

    def apply_environmental_effect(
        self,
        position: tuple[float, float],
        radius: float,
        tint_color: colors.Color,
        intensity: float,
        blend_mode: BlendMode,
        *,
        radius_scale_x: float = 1.0,
        radius_scale_y: float = 1.0,
    ) -> None:
        """Apply a circular environmental effect like lighting or fog."""
        if (
            radius <= 0
            or intensity <= 0
            or self.effect_renderer is None
            or self._radial_gradient_texture is None
        ):
            return

        # Convert tile coordinates to screen coordinates
        screen_x, screen_y = self.console_to_screen_coords(*position)

        # Calculate pixel radius based on tile dimensions
        px_radius_x = max(1.0, radius * self.tile_dimensions[0] * float(radius_scale_x))
        px_radius_y = max(1.0, radius * self.tile_dimensions[1] * float(radius_scale_y))

        # Calculate final color with intensity
        final_color = (
            tint_color[0] / 255.0 * intensity,
            tint_color[1] / 255.0 * intensity,
            tint_color[2] / 255.0 * intensity,
            intensity,
        )

        # Position the effect centered on the given position
        dest_x = screen_x - px_radius_x
        dest_y = screen_y - px_radius_y

        # Build the standard two-triangle quad and queue it for the effect pass.
        vertices = np.zeros(6, dtype=WGPUTexturedQuadRenderer.VERTEX_DTYPE)
        u1, v1, u2, v2 = 0.0, 0.0, 1.0, 1.0
        vertices[0] = ((dest_x, dest_y), (u1, v1), final_color)
        vertices[1] = ((dest_x + 2 * px_radius_x, dest_y), (u2, v1), final_color)
        vertices[2] = ((dest_x, dest_y + 2 * px_radius_y), (u1, v2), final_color)
        vertices[3] = ((dest_x + 2 * px_radius_x, dest_y), (u2, v1), final_color)
        vertices[4] = ((dest_x, dest_y + 2 * px_radius_y), (u1, v2), final_color)
        vertices[5] = (
            (dest_x + 2 * px_radius_x, dest_y + 2 * px_radius_y),
            (u2, v2),
            final_color,
        )
        self.effect_renderer.add_textured_quad(self._radial_gradient_texture, vertices)

    @property
    def locked_content_scale(self) -> int | None:
        """Expose the currently locked DPI/content scale, if detected."""
        return self._locked_content_scale

    def update_dimensions(self, zoom_only: bool = False) -> None:
        """Update dimensions when window size or runtime zoom changes."""
        current_window_width, current_window_height = map(int, self.window.get_size())
        current_framebuffer_width, current_framebuffer_height = map(
            int, self.window.get_framebuffer_size()
        )
        current_window_size = (current_window_width, current_window_height)
        current_framebuffer_size = (
            current_framebuffer_width,
            current_framebuffer_height,
        )

        # Recreate the WGPU surface and context only when the window size changes.
        if self.device and not zoom_only:
            self._recreate_surface_and_context()

        # Update letterbox geometry, tile dimensions, and coordinate converter.
        self._calculate_letterbox_geometry_and_tiles()

        self._last_window_size = current_window_size
        self._last_framebuffer_size = current_framebuffer_size

        # Keep off-screen glyph rendering in sync with the current tile size.
        if self.glyph_renderer is not None:
            self.glyph_renderer.set_tile_dimensions(self._tile_dimensions)

    def prepare_to_present(self) -> None:
        """Prepare for presenting the frame."""
        if (
            self.screen_renderer is None
            or self.ui_renderer is None
            or self.background_renderer is None
            or self.effect_renderer is None
        ):
            return
        self.screen_renderer.begin_frame()
        self.ui_renderer.begin_frame()
        self.background_renderer.begin_frame()
        self.effect_renderer.begin_frame()
        if self.atmospheric_renderer is not None:
            self.atmospheric_renderer.begin_frame()
        if self.rain_renderer is not None:
            self.rain_renderer.begin_frame()
        self._atmospheric_layers = []
        self._rain_state = None

    def finalize_present(self) -> bool:
        """Finalize frame presentation by rendering to screen."""

        if (
            self.screen_renderer is None
            or self.wgpu_context is None
            or self.resource_manager is None
        ):
            self._present_failure_streak = 0
            return False

        current_framebuffer_width, current_framebuffer_height = map(
            int, self.window.get_framebuffer_size()
        )
        current_framebuffer_size = (
            current_framebuffer_width,
            current_framebuffer_height,
        )
        if current_framebuffer_size[0] <= 0 or current_framebuffer_size[1] <= 0:
            # Minimized or otherwise non-renderable - skip presenting this frame.
            self._present_failure_streak = 0
            return False

        try:
            # Get the current surface texture from WGPU context
            surface_texture = self.wgpu_context.get_current_texture()

            # Create command encoder
            command_encoder = self.resource_manager.device.create_command_encoder()

            # Get window size and create surface view
            window_size = self.window.get_framebuffer_size()
            surface_view = surface_texture.create_view()

            # Create render pass that clears the surface for background rendering
            render_pass = command_encoder.begin_render_pass(
                color_attachments=[
                    {
                        "view": surface_view,
                        "resolve_target": None,
                        "clear_value": (
                            0.0,
                            0.0,
                            0.0,
                            1.0,
                        ),  # Black background
                        "load_op": "clear",  # Clear for fresh background
                        "store_op": "store",
                    }
                ]
            )

            # First render background textures (lowest layer)
            if self.background_renderer is not None:
                self.background_renderer.render(
                    render_pass, window_size, self.letterbox_geometry
                )

            # Letterbox region used by atmospheric and rain overlays.
            letterbox = self.letterbox_geometry or (
                0,
                0,
                int(window_size[0]),
                int(window_size[1]),
            )

            # Partition atmospheric layers into ground-only (rendered before
            # sprites) and foreground-affecting (rendered after sprites).
            pre_fg: list[AtmosphericLayerState] = []
            post_fg: list[AtmosphericLayerState] = []
            if self._atmospheric_layers and self.atmospheric_renderer is not None:
                for layer in self._atmospheric_layers:
                    (post_fg if layer.affects_foreground else pre_fg).append(layer)

            for layer in pre_fg:
                self._render_queued_atmospheric_layer(
                    render_pass=render_pass,
                    window_size=window_size,
                    letterbox=letterbox,
                    layer=layer,
                )

            # Then render screen content (actors, particles, tiles)
            self.screen_renderer.render_to_screen(
                render_pass, window_size, self.letterbox_geometry
            )

            for layer in post_fg:
                self._render_queued_atmospheric_layer(
                    render_pass=render_pass,
                    window_size=window_size,
                    letterbox=letterbox,
                    layer=layer,
                )

            # Then render rain overlay on top of world/actors, under effects/UI.
            if self._rain_state is not None and self.rain_renderer is not None:
                rain = self._rain_state
                self.rain_renderer.render(
                    render_pass,
                    window_size,
                    letterbox,
                    rain.viewport_offset,
                    rain.viewport_size,
                    rain.tile_dimensions,
                    rain.intensity,
                    rain.angle,
                    rain.drop_length,
                    rain.advection,
                    rain.drop_spacing,
                    rain.stream_spacing,
                    rain.rain_color,
                    rain.rain_exclusion_mask_buffer,
                    rain.pixel_bounds,
                )

            # Then render environmental effects (discrete effects like smoke puffs)
            if (
                self.effect_renderer is not None
                and self.effect_renderer.vertex_count > 0
            ):
                self.effect_renderer.render(
                    render_pass, window_size, self.letterbox_geometry
                )

            # Finally render UI content on top (menus, dialogs, etc.)
            if self.ui_renderer is not None and self.ui_renderer.vertex_count > 0:
                self.ui_renderer.render(
                    render_pass, window_size, self.letterbox_geometry
                )

            render_pass.end()

            command_buffer = command_encoder.finish()
            self.resource_manager.queue.submit([command_buffer])
            self.wgpu_context.present()
            self._present_failure_streak = 0
            return True
        except Exception:
            self._present_failure_streak += 1
            if self._present_failure_streak == 1 or (
                self._present_failure_streak % self._PRESENT_FAILURE_LOG_INTERVAL == 0
            ):
                logger.exception(
                    "WGPU present failed (streak=%d)",
                    self._present_failure_streak,
                )
            return False

    def _render_queued_atmospheric_layer(
        self,
        *,
        render_pass: wgpu.GPURenderPassEncoder,
        window_size: tuple[PixelCoord, PixelCoord],
        letterbox: PixelRect,
        layer: AtmosphericLayerState,
    ) -> None:
        """Render one queued atmospheric layer through the atmospheric renderer."""
        if self.atmospheric_renderer is None:
            return
        self.atmospheric_renderer.render(
            render_pass,
            window_size,
            letterbox,
            layer.viewport_offset,
            layer.viewport_size,
            layer.map_size,
            layer.sky_exposure_threshold,
            layer.sky_exposure_texture,
            layer.explored_texture,
            layer.visible_texture,
            layer.roof_surface_mask_buffer,
            layer.noise_scale,
            layer.noise_threshold_low,
            layer.noise_threshold_high,
            layer.strength,
            layer.tint_color,
            layer.drift_offset,
            layer.turbulence_offset,
            layer.turbulence_strength,
            layer.turbulence_scale,
            layer.blend_mode,
            layer.pixel_bounds,
        )

    def add_tile_to_screen(
        self,
        char_code: int,
        x_tile: int,
        y_tile: int,
        color: colors.Color,
        bg_color: colors.Color | None = None,
    ) -> None:
        """Add a tile to the screen renderer for batched rendering."""
        if self.screen_renderer is None or self.uv_map is None:
            return

        # Convert tile position to pixel coordinates
        px_x, px_y = self.console_to_screen_coords(x_tile, y_tile)
        tile_w, tile_h = self._tile_dimensions

        # Get UV coordinates for the character
        uv_coords = tuple(self.uv_map[char_code % 256])

        # Convert color to RGBA tuple
        color_rgba = (
            color[0] / 255.0,
            color[1] / 255.0,
            color[2] / 255.0,
            1.0,  # Full opacity
        )

        # Add quad to screen renderer
        self.screen_renderer.add_quad(
            x=px_x,
            y=px_y,
            w=tile_w,
            h=tile_h,
            uv_coords=uv_coords,
            color_rgba=color_rgba,
        )

    def texture_from_numpy(
        self, pixels: np.ndarray, transparent: bool = True
    ) -> wgpu.GPUTexture:
        """Create a WGPU texture from numpy array."""
        # Use base class helper to preprocess pixels
        pixels = self._preprocess_pixels_for_texture(pixels, transparent)

        height, width = pixels.shape[:2]

        # Use the resource manager to create the texture
        assert self.resource_manager is not None, "Resource manager not initialized"
        return self.resource_manager.create_atlas_texture(
            width, height, pixels.tobytes(), "rgba8unorm"
        )

    def present_texture(
        self,
        texture: wgpu.GPUTexture,
        x_tile: float,
        y_tile: float,
        width_tiles: float,
        height_tiles: float,
    ) -> None:
        """Present a texture to the screen."""
        if not isinstance(texture, wgpu.GPUTexture) or self.ui_renderer is None:
            return

        # Convert tile coordinates to pixel coordinates
        px_x1, px_y1 = self.console_to_screen_coords(x_tile, y_tile)
        px_x2, px_y2 = self.console_to_screen_coords(
            x_tile + width_tiles, y_tile + height_tiles
        )

        # Create vertices for this texture quad
        vertices = np.zeros(6, dtype=WGPUTexturedQuadRenderer.VERTEX_DTYPE)
        u1, v1, u2, v2 = 0.0, 0.0, 1.0, 1.0  # Use non-flipped UVs
        color_rgba = (1.0, 1.0, 1.0, 1.0)

        vertices[0] = ((px_x1, px_y1), (u1, v1), color_rgba)
        vertices[1] = ((px_x2, px_y1), (u2, v1), color_rgba)
        vertices[2] = ((px_x1, px_y2), (u1, v2), color_rgba)
        vertices[3] = ((px_x2, px_y1), (u2, v1), color_rgba)
        vertices[4] = ((px_x1, px_y2), (u1, v2), color_rgba)
        vertices[5] = ((px_x2, px_y2), (u2, v2), color_rgba)

        # Queue the texture and vertices for batched rendering
        self.ui_renderer.add_textured_quad(texture, vertices)

    def draw_texture_alpha(
        self,
        texture: wgpu.GPUTexture,
        screen_x: PixelCoord,
        screen_y: PixelCoord,
        alpha: Opacity,
        *,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> None:
        """Draw a texture at pixel coordinates with alpha modulation."""
        if alpha <= 0.0 or not isinstance(texture, wgpu.GPUTexture):
            return
        if self.ui_renderer is None:
            return

        px_x1 = float(screen_x)
        px_y1 = float(screen_y)
        px_x2 = px_x1 + (texture.width * float(scale_x))
        px_y2 = px_y1 + (texture.height * float(scale_y))

        # Create vertices with alpha in the color
        vertices = np.zeros(6, dtype=WGPUTexturedQuadRenderer.VERTEX_DTYPE)
        u1, v1, u2, v2 = 0.0, 0.0, 1.0, 1.0
        color_rgba = (1.0, 1.0, 1.0, float(alpha))

        vertices[0] = ((px_x1, px_y1), (u1, v1), color_rgba)
        vertices[1] = ((px_x2, px_y1), (u2, v1), color_rgba)
        vertices[2] = ((px_x1, px_y2), (u1, v2), color_rgba)
        vertices[3] = ((px_x2, px_y1), (u2, v1), color_rgba)
        vertices[4] = ((px_x1, px_y2), (u1, v2), color_rgba)
        vertices[5] = ((px_x2, px_y2), (u2, v2), color_rgba)

        self.ui_renderer.add_textured_quad(texture, vertices)

    def draw_background(
        self,
        texture: Any,
        x_tile: float,
        y_tile: float,
        width_tiles: float,
        height_tiles: float,
        offset_x_pixels: float = 0.0,
        offset_y_pixels: float = 0.0,
    ) -> None:
        """Queue background texture for batched rendering."""
        if not isinstance(texture, wgpu.GPUTexture) or self.background_renderer is None:
            return

        # Convert tile coordinates to pixel coordinates
        px_x1, px_y1 = self.console_to_screen_coords(x_tile, y_tile)
        px_x2, px_y2 = self.console_to_screen_coords(
            x_tile + width_tiles, y_tile + height_tiles
        )

        # Apply screen shake pixel offset
        px_x1 += offset_x_pixels
        px_x2 += offset_x_pixels
        px_y1 += offset_y_pixels
        px_y2 += offset_y_pixels

        vertices = np.zeros(6, dtype=WGPUTexturedQuadRenderer.VERTEX_DTYPE)
        u1, v1, u2, v2 = 0.0, 0.0, 1.0, 1.0  # Use non-flipped UVs
        color_rgba = (1.0, 1.0, 1.0, 1.0)  # White, no tint

        vertices[0] = ((px_x1, px_y1), (u1, v1), color_rgba)
        vertices[1] = ((px_x2, px_y1), (u2, v1), color_rgba)
        vertices[2] = ((px_x1, px_y2), (u1, v2), color_rgba)
        vertices[3] = ((px_x2, px_y1), (u2, v1), color_rgba)
        vertices[4] = ((px_x1, px_y2), (u1, v2), color_rgba)
        vertices[5] = ((px_x2, px_y2), (u2, v2), color_rgba)

        # Queue the background texture for batched rendering
        self.background_renderer.add_textured_quad(texture, vertices)

    def compose_light_overlay_gpu(
        self,
        dark_texture: Any,
        light_texture: Any,
        lightmap_texture: Any,
        visible_mask_buffer: np.ndarray,
        viewport_bounds: Rect,
        viewport_offset: WorldTilePos,
        pad_tiles: int,
    ) -> wgpu.GPUTexture | None:
        """Compose a light overlay texture fully on GPU.

        Returns ``None`` when required inputs are unavailable.
        """
        if self.light_overlay_composer is None:
            return None
        if not isinstance(dark_texture, wgpu.GPUTexture):
            return None
        if not isinstance(light_texture, wgpu.GPUTexture):
            return None
        if not isinstance(lightmap_texture, wgpu.GPUTexture):
            return None
        if not isinstance(visible_mask_buffer, np.ndarray):
            return None
        if visible_mask_buffer.ndim != 2:
            return None

        tile_dimensions = _infer_compose_tile_dimensions(
            dark_texture.width,
            dark_texture.height,
            int(visible_mask_buffer.shape[0]),
            int(visible_mask_buffer.shape[1]),
        )
        if tile_dimensions is None:
            return None

        return self.light_overlay_composer.compose(
            dark_texture=dark_texture,
            light_texture=light_texture,
            lightmap_texture=lightmap_texture,
            visible_mask_buffer=visible_mask_buffer,
            viewport_bounds=viewport_bounds,
            viewport_offset=viewport_offset,
            pad_tiles=pad_tiles,
            tile_dimensions=tile_dimensions,
        )

    def create_canvas(self, transparent: bool = True) -> Any:
        """Create a WGPU canvas."""
        from brileta.backends.wgpu.canvas import WGPUCanvas

        # Pass the resource_manager to the canvas constructor
        assert self.resource_manager is not None
        return WGPUCanvas(self, self.resource_manager, transparent)

    def _create_radial_gradient_texture(self, resolution: int) -> wgpu.GPUTexture:
        """Create a reusable white radial gradient texture for effect quads."""
        if self.resource_manager is None:
            raise RuntimeError("Resource manager not initialized")

        center = resolution // 2
        y_coords, x_coords = np.ogrid[:resolution, :resolution]
        distances = np.sqrt((x_coords - center) ** 2 + (y_coords - center) ** 2)
        alpha = np.clip(1.0 - distances / center, 0.0, 1.0)

        effect_data = np.zeros((resolution, resolution, 4), dtype=np.uint8)
        effect_data[:, :, :3] = 255
        effect_data[:, :, 3] = (alpha * 255).astype(np.uint8)

        return self.resource_manager.create_atlas_texture(
            width=resolution,
            height=resolution,
            data=effect_data.tobytes(),
            texture_format="rgba8unorm",
        )

    def _calculate_letterbox_geometry_and_tiles(self) -> None:
        """Calculate integer-scaled letterbox geometry and dynamic console size.

        Inputs:
        - Native tile size from the currently loaded tileset
        - Auto-detected content scale from framebuffer/window ratio
        - User-configured TILE_ZOOM

        Derived:
        - display_tile = native_tile * content_scale * effective_zoom
        - console tiles from framebuffer // display_tile
        - centered letterbox offset from leftover pixels
        """
        framebuffer_width, framebuffer_height = map(
            int, self.window.get_framebuffer_size()
        )
        window_width, window_height = map(int, self.window.get_size())
        if framebuffer_width <= 0 or framebuffer_height <= 0:
            return

        native_width, native_height = self.native_tile_size
        content_scale = self._detect_content_scale(
            framebuffer_width=framebuffer_width,
            framebuffer_height=framebuffer_height,
            window_width=window_width,
            window_height=window_height,
        )
        requested_zoom = max(config.ZOOM_STOPS[0], config.TILE_ZOOM)

        # Snap the request to the highest configured stop at or below the
        # requested zoom, then walk down through the stops until the console
        # stays above the UI layout safety floor.
        candidate_zooms = [
            zoom for zoom in config.ZOOM_STOPS if zoom <= requested_zoom
        ] or [config.ZOOM_STOPS[0]]
        effective_zoom = candidate_zooms[0]
        for candidate_zoom in reversed(candidate_zooms):
            candidate_tile_width = round(native_width * content_scale * candidate_zoom)
            candidate_tile_height = round(
                native_height * content_scale * candidate_zoom
            )
            candidate_console_width, candidate_console_height = (
                self._calculate_console_tile_dimensions(
                    framebuffer_width,
                    framebuffer_height,
                    candidate_tile_width,
                    candidate_tile_height,
                )
            )
            if (
                candidate_console_width >= config.MIN_CONSOLE_WIDTH
                and candidate_console_height >= config.MIN_CONSOLE_HEIGHT
            ):
                effective_zoom = candidate_zoom
                break

        display_tile_width = round(native_width * content_scale * effective_zoom)
        display_tile_height = round(native_height * content_scale * effective_zoom)
        console_width, console_height = self._calculate_console_tile_dimensions(
            framebuffer_width,
            framebuffer_height,
            display_tile_width,
            display_tile_height,
        )

        self._console_width_tiles = console_width
        self._console_height_tiles = console_height
        self._scale_factor = content_scale * effective_zoom
        self._tile_dimensions = (display_tile_width, display_tile_height)
        self.letterbox_geometry = super()._calculate_letterbox_geometry(
            framebuffer_width,
            framebuffer_height,
            display_tile_width,
            display_tile_height,
        )
        self._setup_coordinate_converter()

    def _coordinate_converter_fallback_scaled_size(self) -> tuple[int, int]:
        """Use current framebuffer dimensions when letterbox geometry is unavailable."""
        width, height = self.window.get_framebuffer_size()
        return (int(width), int(height))

    def _observe_content_scale(
        self,
        *,
        framebuffer_width: int,
        framebuffer_height: int,
        window_width: int,
        window_height: int,
    ) -> int:
        """Estimate content scale from current per-window and ratio signals."""
        candidates: list[int] = [1]

        # Preferred source: per-window content scale.
        scale_x, scale_y = self.get_display_scale_factor()
        window_scale = max(1, round(max(1.0, float(scale_x), float(scale_y))))
        candidates.append(window_scale)

        # Fallback/guard: ratio-derived estimate.
        ratio_scale_w = 1
        ratio_scale_h = 1
        if window_width > 0 and window_height > 0:
            ratio_scale_w = max(1, round(framebuffer_width / window_width))
            ratio_scale_h = max(1, round(framebuffer_height / window_height))
            candidates.append(ratio_scale_w)
            candidates.append(ratio_scale_h)
        return max(candidates)

    def _detect_content_scale(
        self,
        *,
        framebuffer_width: int,
        framebuffer_height: int,
        window_width: int,
        window_height: int,
    ) -> int:
        """Detect effective DPI/content scale from multiple GLFW signals.

        We lock scale to avoid fullscreen flicker, but allow relocking when
        a new scale is observed consistently (e.g. window moved between mixed-DPI
        monitors).
        """
        observed_scale = self._observe_content_scale(
            framebuffer_width=framebuffer_width,
            framebuffer_height=framebuffer_height,
            window_width=window_width,
            window_height=window_height,
        )
        if self._locked_content_scale is None:
            self._locked_content_scale = observed_scale
            return observed_scale

        if observed_scale == self._locked_content_scale:
            self._pending_relock_content_scale = None
            self._pending_relock_content_scale_frames = 0
            return self._locked_content_scale

        if observed_scale != self._pending_relock_content_scale:
            self._pending_relock_content_scale = observed_scale
            self._pending_relock_content_scale_frames = 1
            return self._locked_content_scale

        self._pending_relock_content_scale_frames += 1
        if (
            self._pending_relock_content_scale_frames
            < self._CONTENT_SCALE_RELOCK_STABLE_SAMPLES
        ):
            return self._locked_content_scale

        self._locked_content_scale = observed_scale
        self._pending_relock_content_scale = None
        self._pending_relock_content_scale_frames = 0
        return self._locked_content_scale

    def set_atmospheric_layer(
        self,
        viewport_offset: WorldTilePos,
        viewport_size: tuple[int, int],
        map_size: tuple[int, int],
        sky_exposure_threshold: float,
        sky_exposure_texture: wgpu.GPUTexture | None,
        explored_texture: wgpu.GPUTexture | None,
        visible_texture: wgpu.GPUTexture | None,
        roof_surface_mask_buffer: np.ndarray | None,
        noise_scale: float,
        noise_threshold_low: float,
        noise_threshold_high: float,
        strength: float,
        tint_color: colors.Color,
        drift_offset: ViewOffset,
        turbulence_offset: float,
        turbulence_strength: float,
        turbulence_scale: float,
        blend_mode: str,
        pixel_bounds: PixelRect,
        *,
        affects_foreground: bool = True,
    ) -> None:
        """Store atmospheric layer data for rendering this frame."""
        self._atmospheric_layers.append(
            AtmosphericLayerState(
                viewport_offset=viewport_offset,
                viewport_size=viewport_size,
                map_size=map_size,
                sky_exposure_threshold=sky_exposure_threshold,
                sky_exposure_texture=sky_exposure_texture,
                explored_texture=explored_texture,
                visible_texture=visible_texture,
                roof_surface_mask_buffer=roof_surface_mask_buffer,
                noise_scale=noise_scale,
                noise_threshold_low=noise_threshold_low,
                noise_threshold_high=noise_threshold_high,
                strength=strength,
                tint_color=tint_color,
                drift_offset=drift_offset,
                turbulence_offset=turbulence_offset,
                turbulence_strength=turbulence_strength,
                turbulence_scale=turbulence_scale,
                blend_mode=blend_mode,
                pixel_bounds=pixel_bounds,
                affects_foreground=affects_foreground,
            )
        )

    def set_rain_effect(
        self,
        viewport_offset: WorldTilePos,
        viewport_size: tuple[int, int],
        tile_dimensions: TileDimensions,
        intensity: float,
        angle: float,
        drop_length: float,
        advection: TileDisplacement,
        drop_spacing: float,
        stream_spacing: float,
        rain_color: colors.Color,
        rain_exclusion_mask_buffer: np.ndarray | None,
        pixel_bounds: PixelRect,
    ) -> None:
        """Store rain effect data for rendering this frame."""
        self._rain_state = RainEffectState(
            viewport_offset=viewport_offset,
            viewport_size=viewport_size,
            tile_dimensions=tile_dimensions,
            intensity=intensity,
            angle=angle,
            drop_length=drop_length,
            advection=advection,
            drop_spacing=drop_spacing,
            stream_spacing=stream_spacing,
            rain_color=rain_color,
            rain_exclusion_mask_buffer=rain_exclusion_mask_buffer,
            pixel_bounds=pixel_bounds,
        )

    def draw_debug_tile_grid(
        self,
        view_origin: WorldTilePos,
        view_size: tuple[int, int],
        offset_pixels: ViewOffset,
    ) -> None:
        """Render a 1-pixel cyan tile grid overlay for the given view bounds."""
        if self.screen_renderer is None or self.uv_map is None:
            return

        origin_x, origin_y = view_origin
        width_tiles, height_tiles = view_size
        offset_x, offset_y = offset_pixels

        px_left, px_top = self.console_to_screen_coords(origin_x, origin_y)
        px_right, px_bottom = self.console_to_screen_coords(
            origin_x + width_tiles, origin_y + height_tiles
        )

        left = round(px_left + offset_x)
        top = round(px_top + offset_y)
        width_px = round(px_right - px_left)
        height_px = round(px_bottom - px_top)

        if width_px <= 0 or height_px <= 0:
            return

        uv = self.uv_map[self.SOLID_BLOCK_CHAR]
        color_rgba = (
            colors.CYAN[0] / 255.0,
            colors.CYAN[1] / 255.0,
            colors.CYAN[2] / 255.0,
            1.0,
        )

        # Vertical grid lines
        for i in range(width_tiles + 1):
            px_x, _ = self.console_to_screen_coords(origin_x + i, origin_y)
            x = round(px_x + offset_x)
            self.screen_renderer.add_quad(x, top, 1, height_px, uv, color_rgba)

        # Horizontal grid lines
        for j in range(height_tiles + 1):
            _, px_y = self.console_to_screen_coords(origin_x, origin_y + j)
            y = round(px_y + offset_y)
            self.screen_renderer.add_quad(left, y, width_px, 1, uv, color_rgba)

    def cleanup(self) -> None:
        """Clean up WGPU resources before shutdown."""
        if self.resource_manager is not None:
            self.resource_manager.release_all()

        # Clear references to help with cleanup order
        self.screen_renderer = None
        self.glyph_renderer = None
        self.ui_renderer = None
        self.background_renderer = None
        self.effect_renderer = None
        self.atmospheric_renderer = None
        self.rain_renderer = None
        self.light_overlay_composer = None
        self._radial_gradient_texture = None
        self.atlas_texture = None
        self.outlined_atlas_texture = None
        self.blurred_atlas_texture = None
        self._atlas_manager = None
        self._sprite_atlas = None
        self.shader_manager = None
        self.resource_manager = None
        self._world_view_cpu_buffer = None
        self._rain_state = None

        # Let WGPU context cleanup happen naturally
        self.wgpu_context = None

    def release_texture(self, texture: Any) -> None:
        """Release WGPU texture resources."""
        if texture is not None and hasattr(texture, "destroy"):
            texture.destroy()
