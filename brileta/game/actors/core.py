"""
Actors in the game world.

Defines the Actor class - the fundamental building block for all objects that exist
in the game world and participate in the turn-based simulation.

Actor:
    Any object with a position that can be rendered, interacted with, and updated
    each turn. Actors use a component-based architecture where different capabilities
    (health, inventory, AI, stats, visual effects) can be mixed and matched based on
    what each specific actor needs.

Examples of actors:
    - Player character: has stats, health, inventory, visual effects, no AI
    - NPCs and monsters: has stats, health, inventory, visual effects, AI
    - Interactive objects: doors with health, chests with inventory
    - Simple objects: decorative items with just position and appearance
    - Complex mechanisms: traps with AI timing and visual effects

The component system allows actors to be as simple or complex as needed:
    - A decorative statue: just position, character, and color
    - A treasure chest: position, appearance, inventory component
    - A breakable door: position, appearance, health component
    - A monster: all components for full agency and capability

This unified approach eliminates the need for separate actor hierarchies while
maintaining flexibility through optional components.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from brileta import colors, config
from brileta.config import DEFAULT_ACTOR_SPEED
from brileta.events import (
    FloatingTextEvent,
    FloatingTextSize,
    FloatingTextValence,
    publish_event,
)
from brileta.game.action_plan import ActivePlan
from brileta.game.actors import conditions
from brileta.game.enums import CreatureSize, InjuryLocation
from brileta.game.items.item_core import Item
from brileta.sound.emitter import SoundEmitter
from brileta.sprites.characters import (
    CHARACTER_FRAMES_PER_FACING as _CHARACTER_FRAMES_PER_FACING,
)
from brileta.sprites.characters import (
    CHARACTER_POSE_COUNT as _CHARACTER_POSE_COUNT,
)
from brileta.types import (
    ActorId,
    Facing,
    FixedTimestep,
    SpriteUV,
    TileCoord,
    WorldTileCoord,
    WorldTilePos,
)
from brileta.view.animation import MoveAnimation

from .ai import AIComponent, disposition_label
from .ai.personality import PersonalityComponent
from .components import (
    CharacterInventory,
    ConditionsComponent,
    EnergyComponent,
    HealthComponent,
    InventoryComponent,
    ModifiersComponent,
    StatsComponent,
    StatusEffectsComponent,
    VisualEffectsComponent,
)
from .conditions import Injury
from .idle_animation import (
    IdleAnimationProfile,
    create_profile_for_size,
    scale_for_size,
)

if TYPE_CHECKING:
    from brileta.controller import Controller
    from brileta.game.actions.base import GameIntent
    from brileta.game.actions.discovery import ActionOption
    from brileta.game.actors.ai.goals import Goal
    from brileta.game.actors.identity import NPCIdentity
    from brileta.game.actors.indicators import IndicatorKind
    from brileta.game.actors.needs import Need
    from brileta.game.actors.offers import Offer
    from brileta.game.game_world import GameWorld
    from brileta.sprites.characters import CharacterPresentationProfile
    from brileta.sprites.quadrupeds import QuadrupedPreset

_CHARACTER_DIRECTIONAL_POSE_INDEX: dict[Facing, int] = {
    Facing.SOUTH: 0,
    Facing.NORTH: 1,
    Facing.WEST: 2,
    Facing.EAST: 3,
}

# After an actor's last step it holds that walk frame (its last footfall) for
# this long, then settles to the neutral standing pose. Long enough that
# continuous walking or wandering (steps with small gaps) keeps re-arming it and
# never reaches idle; only stopping for a real beat lets it lapse to stand. Tune
# to taste.
_IDLE_SETTLE_DELAY_S: float = 2.0


@dataclass
class CharacterLayer:
    """A single character in a multi-character visual composition.

    Used to create rich visual representations of actors by layering multiple
    ASCII characters at sub-tile offsets. Similar to how decals and blood
    splatters use sub-tile positioning for visual richness.

    Attributes:
        char: The ASCII character to display.
        color: RGB color tuple for the character.
        offset_x: Sub-tile horizontal offset (-0.5 to 0.5, 0 = center).
        offset_y: Sub-tile vertical offset (-0.5 to 0.5, 0 = center).
        scale_x: Horizontal scale factor, multiplied with actor's visual_scale.
        scale_y: Vertical scale factor, multiplied with actor's visual_scale.
    """

    char: str
    color: colors.Color
    offset_x: float = 0.0
    offset_y: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0


class Actor:
    """Any object that exists in the game world and participates in the simulation.

    Actors represent all interactive and non-interactive objects in the game world.
    They use a component-based architecture where different capabilities can be
    added or omitted based on what each specific actor needs to do.

    Note: Actors are distinct from Items (weapons, consumables, etc.). Items are pure
    gameplay objects with no world position; they exist within inventory systems.
    Actors are world objects with coordinates that can contain, drop, or represent
    Items. When you see "a sword on the ground," that's an Actor containing a sword
    Item.

    All actors have basic properties like position, appearance, and the ability to
    participate in the turn-based update cycle. Beyond that, actors can optionally
    have a suite of components to define their capabilities:

    Core Data Components:
    - Stats: Ability scores like strength, toughness, intelligence.
    - Health: Hit points, armor, damage/healing mechanics.
    - Inventory: Item storage and equipment management. Also stores Conditions.

    Action & Turn-Taking Components:
    - Energy: Manages the actor's action economy, including speed, energy
      accumulation, and the ability to take turns.

    Behavioral Components:
    - AI: Autonomous decision-making and behavior for NPCs.
    - VisualEffects: Manages rendering feedback like damage flashes.
    - LightSource: A dynamic light that affects the game world.

    Effect & Modifier Components:
    - Modifiers: The primary public interface for querying an actor's current
      state. This facade provides a unified view of all active StatusEffects
      and Conditions, answering questions like "does this actor have advantage?"
      or "what is their final movement speed?". **Most external systems should
      interact with `actor.modifiers` rather than the individual effect
      components.**
    - StatusEffects: Manages temporary, non-inventory effects (e.g., "Focused").
    - Conditions: Manages long-term conditions that take up inventory space
      (e.g., "Injured", "Poisoned"). This is a convenience wrapper around
      the inventory.

    This component system ensures that actors only pay the cost (memory,
    computation) for the capabilities they actually use, while maintaining a
    unified and clear interface for game systems.
    """

    _next_actor_id: ActorId = ActorId(1)

    ai: AIComponent | None

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        return isinstance(other, Actor) and self.actor_id == other.actor_id

    def __hash__(self) -> int:
        # actor_id is an int; ints hash to themselves, so skip
        # the extra hash() wrapper call.
        return self.actor_id

    def __init__(
        self,
        x: WorldTileCoord,
        y: WorldTileCoord,
        ch: str,
        color: colors.Color,
        name: str = "<Unnamed Actor>",
        stats: StatsComponent | None = None,
        health: HealthComponent | None = None,
        inventory: InventoryComponent | None = None,
        visual_effects: VisualEffectsComponent | None = None,
        ai: AIComponent | None = None,
        energy: EnergyComponent | None = None,
        # World and appearance
        game_world: GameWorld | None = None,
        blocks_movement: bool = True,
        shadow_height: int = 1,
        visual_scale: float = 1.0,
        character_layers: list[CharacterLayer] | None = None,
        sprite_uv: SpriteUV | None = None,
        sprite_ground_anchor_y: float = 1.0,
        cover_bonus: int = 0,
        archetype_name: str | None = None,
    ) -> None:
        # === Core Identity & World Presence ===
        self.actor_id: ActorId = Actor._next_actor_id
        Actor._next_actor_id = ActorId(Actor._next_actor_id + 1)

        self.x: WorldTileCoord = x
        self.y: WorldTileCoord = y

        # INTERPOLATION TRACKING: Previous position for smooth movement
        # These are updated each fixed timestep to enable linear interpolation
        # between logic steps, creating smooth movement independent of visual framerate
        self.prev_x: WorldTileCoord = x
        self.prev_y: WorldTileCoord = y

        # Visual position (deliberately typed as floats but in world tile space)
        self.render_x: float = float(x)
        self.render_y: float = float(y)
        self.ch = ch
        self.color = color
        self.name = name
        self.archetype_name = archetype_name
        self.visual_scale = visual_scale
        self.character_layers = character_layers  # Multi-char visual composition
        # UV coordinates into the dynamic sprite atlas.  When set, the actor
        # renders from the sprite atlas instead of the CP437 glyph atlas.
        self.sprite_uv = sprite_uv
        # Optional directional sprite set used for facing-aware rendering.
        self.character_sprite_uvs: tuple[SpriteUV, ...] | None = None
        # Last movement direction. Persists while standing still.
        self.facing: Facing = Facing.SOUTH
        # Walk cycle frame (0/1) toggled on each move. The actor holds whichever
        # walk frame it last stepped on between steps; it settles to the standing
        # pose only after staying still past the idle-settle delay.
        self.walk_frame: int = 0
        # Seconds remaining before an idle actor settles from its last walk frame
        # to the standing pose. Re-armed on every step; ticked down by the
        # animation manager. While > 0 the last walk frame is held.
        self._idle_settle_time: float = 0.0
        # Sprite ground-anchor within the tile in [0, 1], measured from top.
        # 1.0 = tile bottom, 0.5 = tile center.
        self.sprite_ground_anchor_y = sprite_ground_anchor_y
        # Normalized (u0, v0, u1, v1) opaque bounds within the sprite quad, set
        # when the sprite is packed. Used to tighten pointer hit testing to the
        # visible silhouette rather than the padded quad. None for glyph actors.
        self.sprite_content_bbox: tuple[float, float, float, float] | None = None
        self.has_complex_visuals = False  # Flag for actors with particle effects, etc.
        self.gw = game_world
        self.blocks_movement = blocks_movement
        self.shadow_height = shadow_height
        # Defensive bonus this actor grants to adjacent targets.
        self.cover_bonus = cover_bonus

        # === Core Data Components ===
        self.stats = stats
        self.health = health
        self.inventory = inventory

        # === Dependent & Facade Components ===
        self.status_effects = StatusEffectsComponent(self)
        self.conditions = (
            ConditionsComponent(self.inventory)
            if isinstance(self.inventory, CharacterInventory)
            else None
        )
        self.modifiers = ModifiersComponent(actor=self)

        # Energy is optional - static objects like containers don't need it.
        # Set the back-reference now that self exists.
        self.energy = energy
        if self.energy is not None:
            self.energy.actor = self

        # === Behavioral/Optional Components ===
        self.ai = ai
        self.visual_effects = visual_effects
        self.sound_emitters: list[SoundEmitter] | None = None

        # === Animation Control ===
        # Flag to indicate if this actor is under animation control
        self._animation_controlled: bool = False
        # The newest MoveAnimation controlling this actor. An older in-flight
        # glide checks this to drop out silently when superseded by a newer
        # step (see MoveAnimation.update), keeping rapid chained steps seamless.
        self._active_move_animation: MoveAnimation | None = None

        # === Final Setup & Registration ===
        # This should come last, ensuring the actor is fully constructed
        # before being registered with external systems.
        # Light source attachment removed in Phase 3 - new lighting system handles this

    def __repr__(self) -> str:
        """Return a debug representation of this actor."""
        fields = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{self.__class__.__name__}({fields})"

    def move(
        self,
        dx: TileCoord,
        dy: TileCoord,
        controller: Controller | None = None,
        duration: float = 0.1,
        ease_power: float = config.DEFAULT_MOVE_EASE_POWER,
    ) -> None:
        """Move the actor and automatically create movement animation.

        Args:
            dx: Change in x coordinate
            dy: Change in y coordinate
            controller: Controller to queue animation with (if available)
            duration: Animation duration in seconds. Defaults to 0.1s.
            ease_power: Ease-out strength for the glide. 1.0 is linear
                (chained ambient strolls), 2.0 is a punchy single-step accent.
        """
        # Store old position for animation
        old_x, old_y = self.x, self.y

        # Snapshot previous position for interpolation BEFORE updating.
        # This makes the cost O(actors that moved) instead of O(all dynamic actors).
        self.prev_x = old_x
        self.prev_y = old_y

        # Update logical position
        self.x += dx
        self.y += dy

        # Persist the actor's movement facing and step animation phase.
        moving = dx != 0 or dy != 0
        if moving:
            if dy != 0:
                self.facing = Facing.SOUTH if dy > 0 else Facing.NORTH
            else:
                self.facing = Facing.EAST if dx > 0 else Facing.WEST
            self.walk_frame = 1 - self.walk_frame
        # The walk cycle only plays when there is an animation manager to tick the
        # idle-settle timer back to stand; without one a walk frame would stick
        # mid-stride, so fall back to the standing pose.
        walking = (
            moving
            and controller is not None
            and hasattr(controller, "animation_manager")
        )
        if walking and controller is not None:
            # Re-arm the idle-settle timer and register with the animation manager
            # so it gets ticked down; each step pushes idle further off, so only a
            # real stop lets it lapse to the standing pose.
            self._idle_settle_time = _IDLE_SETTLE_DELAY_S
            controller.animation_manager.track_idle(self)
        self._update_active_sprite_uv(moving=walking)

        if self.gw:
            self.gw.actor_spatial_index.update(self)
            self.gw.on_actor_moved(self)

        # Automatically create animation if controller available
        if controller and hasattr(controller, "animation_manager"):
            # If a previous glide is still in flight, chain from the current
            # render position instead of the old tile corner, so back-to-back
            # steps (held-key movement) stay seamless under timing jitter.
            if self._animation_controlled:
                start_pos = (self.render_x, self.render_y)
            else:
                start_pos = (float(old_x), float(old_y))
            end_pos = (float(self.x), float(self.y))
            animation = MoveAnimation(
                self, start_pos, end_pos, duration=duration, ease_power=ease_power
            )
            controller.animation_manager.add(animation)

    def _update_active_sprite_uv(self, moving: bool) -> None:
        """Resolve and set the active sprite UV for the current pose state.

        The pose set is grouped by facing (S, N, W, E), each facing followed by
        its two walk frames: ``[stand, walk_a, walk_b]``. While moving, the frame
        alternates between the two walk frames by ``walk_frame``; when idle it is
        the standing frame.
        """
        pose_uvs = self.character_sprite_uvs
        if pose_uvs is None or len(pose_uvs) < _CHARACTER_POSE_COUNT:
            return

        facing_base = (
            _CHARACTER_DIRECTIONAL_POSE_INDEX[self.facing]
            * _CHARACTER_FRAMES_PER_FACING
        )
        # Frame 0 is the standing pose; 1 and 2 are the two walk frames.
        frame_offset = 1 + self.walk_frame if moving else 0
        self.sprite_uv = pose_uvs[facing_base + frame_offset]

    def tick_idle_settle(self, dt: FixedTimestep) -> bool:
        """Count down the idle-settle timer; settle to stand when it lapses.

        Returns ``True`` while the actor is still holding its last walk frame
        (timer > 0) and ``False`` once it has settled to the standing pose, so
        the animation manager can stop ticking it. The held walk frame is left
        untouched until the timer lapses.
        """
        if self._idle_settle_time <= 0.0:
            self._update_active_sprite_uv(moving=False)
            return False
        self._idle_settle_time -= dt
        if self._idle_settle_time <= 0.0:
            self._idle_settle_time = 0.0
            self._update_active_sprite_uv(moving=False)
            return False
        return True

    def teleport(self, x: WorldTileCoord, y: WorldTileCoord) -> None:
        """Instantly move the actor's logical and visual position."""
        self.x = x
        self.y = y
        # Snap prev to destination so interpolation produces no glide.
        self.prev_x = x
        self.prev_y = y
        self.render_x = float(x)
        self.render_y = float(y)
        if self.gw:
            self.gw.actor_spatial_index.update(self)
            self.gw.on_actor_moved(self)

    def take_damage(self, amount: int, damage_type: str = "normal") -> None:
        """Handle damage to the actor.

        That includes:
        - Update health math.
        - Visual feedback (flash and floating text).
        - Handle death consequences, if any.

        Args:
            amount: Amount of damage to take
            damage_type: "normal" or "radiation"
        """
        # Visual feedback.
        if self.visual_effects:
            self.visual_effects.flash(colors.RED)

        if self.health:
            actual_damage = amount

            if damage_type == "radiation":
                initial_hp = self.health.hp
                self.health._apply_damage(amount)

                actual_damage = initial_hp - self.health.hp
                if isinstance(self.inventory, CharacterInventory) and actual_damage > 0:
                    for _ in range(actual_damage):
                        if (
                            self.inventory.get_used_inventory_slots()
                            < self.inventory.total_inventory_slots
                        ):
                            if self.conditions is not None:
                                self.conditions.add_condition(conditions.Rads())
                            else:
                                break
            else:
                # Delegate health math to the health component.
                self.health._apply_damage(amount)

            # Emit floating text: skull for lethal damage, number otherwise
            if actual_damage > 0:
                died = not self.health.is_alive()
                publish_event(
                    FloatingTextEvent(
                        text="💀" if died else f"-{actual_damage}",
                        target_actor_id=self.actor_id,
                        valence=FloatingTextValence.NEGATIVE,
                        size=FloatingTextSize.LARGE
                        if died
                        else FloatingTextSize.NORMAL,
                        duration=1.2 if died else None,
                        color=(200, 200, 200) if died else None,  # Light gray skull
                        world_x=self.x,
                        world_y=self.y,
                    )
                )

            if not self.health.is_alive():
                # Handle death consequences.
                self.ch = "x"
                self.color = colors.DEAD
                self.blocks_movement = False
                self.shadow_height = 0

                # Release animation control and snap render position to logical.
                # This prevents corpses from sliding if killed mid-animation.
                self._animation_controlled = False
                self.render_x = float(self.x)
                self.render_y = float(self.y)

                # If this actor was selected, deselect it.
                if self.gw and self.gw.selected_actor == self:
                    self.gw.selected_actor = None

    def heal(self, amount: int | None = None) -> int:
        """Heal the actor.

        Handles:
        - Health math (delegated to HealthComponent)
        - Visual feedback (green flash and floating text)

        Args:
            amount: Amount to heal. If None, restore to full HP.

        Returns:
            Actual amount healed (may be less than requested if at/near max HP).
        """
        if not self.health:
            return 0

        before = self.health.hp

        if amount is None:
            # Full restore
            self.health.heal_to_full()
        else:
            self.health._apply_healing(amount)

        healed = self.health.hp - before

        if healed > 0:
            # Visual feedback
            if self.visual_effects:
                self.visual_effects.flash(colors.GREEN)

            # Emit floating text showing amount healed
            publish_event(
                FloatingTextEvent(
                    text=f"+{healed}",
                    target_actor_id=self.actor_id,
                    valence=FloatingTextValence.POSITIVE,
                    world_x=self.x,
                    world_y=self.y,
                )
            )

        return healed

    def add_sound_emitter(self, emitter: SoundEmitter) -> None:
        """Add a sound emitter to this actor.

        Args:
            emitter: The SoundEmitter to add
        """
        if self.sound_emitters is None:
            self.sound_emitters = []
        self.sound_emitters.append(emitter)

    def update_turn(self, controller: Controller) -> None:
        """Advance ongoing status effects for this actor.

        This method should be called once at the *start* of each round. It
        processes active status effects, decrementing their duration and removing
        them when they expire. NPC AI or other per-turn logic could also be
        triggered here in the future.
        """
        # Delegate status effect updates to the component
        self.status_effects.update_turn()

        # Delegate condition turn effects to the component
        if self.conditions is not None:
            self.conditions.apply_turn_effects(self)

    def get_next_action(self, controller: Controller) -> GameIntent | None:
        """
        Determines the next action for this actor.
        """
        return None

    def get_target_description(self, viewer: Character | None = None) -> str | None:
        """Return a short description for the action panel."""
        return None

    def get_contextual_actions(
        self, controller: Controller, player: Character
    ) -> list[ActionOption]:
        """Return context-sensitive actions for the action panel."""
        return []


class Character(Actor):
    """A character (player, NPC, monster) with full capabilities.

    Characters have stats, health, inventory, and visual effects. They can think,
    fight, carry items, and participate fully in the simulation.

    Type-safe wrapper - guarantees certain components exist. All the actual
    functionality still comes from the components.
    """

    def __init__(
        self,
        x: int,
        y: int,
        ch: str,
        color: colors.Color,
        name: str,
        game_world: GameWorld | None = None,
        strength: int = 0,
        toughness: int = 0,
        agility: int = 0,
        observation: int = 0,
        intelligence: int = 0,
        demeanor: int = 0,
        weirdness: int = 0,
        ai: AIComponent | None = None,
        starting_weapon: Item | None = None,
        num_ready_slots: int = 2,
        speed: int = DEFAULT_ACTOR_SPEED,
        creature_size: CreatureSize = CreatureSize.MEDIUM,
        idle_profile: IdleAnimationProfile | None = None,
        visual_scale: float | None = None,
        shadow_height: int | None = None,
        **kwargs,
    ) -> None:
        """
        Instantiate Character.

        Args:
            x, y: Starting position
            ch: Character to display
            color: Display color
            name: Character name
            game_world: World to exist in
            strength, toughness, etc.: Ability scores
            ai: AI component for autonomous behavior (None for player)
            starting_weapon: Initial equipped weapon
            num_ready_slots: The number of ready slots this character should have
            speed: Action speed (higher = more frequent actions)
            creature_size: Size category for idle animation and visual_scale defaults
            idle_profile: Custom idle animation profile (overrides creature_size)
            visual_scale: Rendering scale factor (overrides size-based default).
                If None, derived from creature_size via scale_for_size().
            shadow_height: Shadow height for shadow casting. If None,
                creature_size.shadow_height is used.
            **kwargs: Additional Actor parameters
        """
        stats = StatsComponent(
            strength=strength,
            toughness=toughness,
            agility=agility,
            observation=observation,
            intelligence=intelligence,
            demeanor=demeanor,
            weirdness=weirdness,
        )

        # Create idle animation profile from size if not explicitly provided
        profile = idle_profile or create_profile_for_size(creature_size)
        visual_effects_component = VisualEffectsComponent(idle_profile=profile)

        # Derive visual_scale from creature_size if not explicitly provided
        effective_visual_scale = (
            visual_scale if visual_scale is not None else scale_for_size(creature_size)
        )

        # Derive shadow_height from creature_size if not explicitly provided
        effective_shadow_height = (
            shadow_height if shadow_height is not None else creature_size.shadow_height
        )

        super().__init__(
            x=x,
            y=y,
            ch=ch,
            color=color,
            name=name,
            game_world=game_world,
            stats=stats,
            health=HealthComponent(stats),
            inventory=CharacterInventory(stats, num_ready_slots, actor=self),
            visual_effects=visual_effects_component,
            ai=ai,
            energy=EnergyComponent(speed=speed),
            visual_scale=effective_visual_scale,
            shadow_height=effective_shadow_height,
            **kwargs,
        )

        # ActionPlan system for multi-step actions (approach + execute)
        self.active_plan: ActivePlan | None = None

        # Whether this character can plan routes through closed doors and
        # open them. Defaults to False; NPC overrides via its constructor.
        self.can_open_doors: bool = False

        # Type narrowing - these are guaranteed to exist for Characters.
        self.stats: StatsComponent
        self.health: HealthComponent
        self.inventory: CharacterInventory
        self.visual_effects: VisualEffectsComponent
        self.modifiers: ModifiersComponent
        self.conditions: ConditionsComponent
        self.energy: EnergyComponent

        if starting_weapon:
            self.inventory.equip_to_slot(starting_weapon, 0)

    def can_use_two_handed_weapons(self) -> bool:
        """Return ``False`` if both arms are injured."""
        arm_injuries = [
            c
            for c in self.conditions.get_conditions_by_type(Injury)
            if isinstance(c, Injury)
            and c.injury_location
            in {
                InjuryLocation.LEFT_ARM,
                InjuryLocation.RIGHT_ARM,
            }
        ]
        return len({c.injury_location for c in arm_injuries}) < 2

    def get_next_action(self, controller: Controller) -> GameIntent | None:
        """Return the next action for this character.

        For player: TurnManager handles active_plan via _get_intent_from_plan().
        For NPCs: AI component returns actions, and plan advancement is handled
        by TurnManager.process_all_npc_reactions().

        This base implementation returns None. Subclasses may override to
        provide AI-driven behavior.
        """
        return None

    def get_target_description(self, viewer: Character | None = None) -> str | None:
        """Return a descriptive label for this character."""
        if not self.health.is_alive():
            return "Deceased"

        parts = [f"HP: {self.health.hp}/{self.health.max_hp}"]
        if self.ai is not None and viewer is not None:
            relationship = self.ai.disposition_toward(viewer)
            parts.append(disposition_label(relationship))

        return " | ".join(parts)

    def get_contextual_actions(
        self, controller: Controller, player: Character
    ) -> list[ActionOption]:
        """Return actions available when targeting this character."""
        from brileta.game.actions.discovery import ActionCategory, ActionDiscovery

        discovery = (
            controller.action_discovery
            if hasattr(controller, "action_discovery")
            else ActionDiscovery()
        )

        if self is player:
            all_actions = discovery.get_available_options(controller, player)
            return [
                action
                for action in all_actions
                if action.category
                in (
                    ActionCategory.ITEMS,
                    ActionCategory.ENVIRONMENT,
                )
            ]

        return discovery.get_options_for_target(controller, player, self)


class PC(Character):
    """A player character.

    Type-safe wrapper - guarantees certain components exist. All the actual
    functionality still comes from the components.
    """

    def __init__(
        self,
        x: int,
        y: int,
        ch: str,
        color: colors.Color,
        name: str,
        game_world: GameWorld | None = None,
        strength: int = 0,
        toughness: int = 0,
        agility: int = 0,
        observation: int = 0,
        intelligence: int = 0,
        demeanor: int = 0,
        weirdness: int = 0,
        starting_weapon: Item | None = None,
        num_ready_slots: int = 2,
        speed: int = DEFAULT_ACTOR_SPEED,
        identity: NPCIdentity | None = None,
        character_presentation: CharacterPresentationProfile | None = None,
    ) -> None:
        """Instantiate PC.

        Args:
            x, y: Starting position
            ch: Character to display
            color: Display color
            name: Character name
            game_world: World to exist in
            strength, toughness, etc.: Ability scores
            light_source: Optional light source
            starting_weapon: Initial equipped weapon
            num_ready_slots: The number of ready slots this character should have
            speed: Action speed (higher = more frequent actions)
            identity: Optional dialogue identity for player-facing text.
            character_presentation: Optional visual presentation profile for
                procedural humanoid sprites. It has no gameplay effect.
        """
        super().__init__(
            x=x,
            y=y,
            ch=ch,
            color=color,
            name=name,
            game_world=game_world,
            strength=strength,
            toughness=toughness,
            agility=agility,
            observation=observation,
            intelligence=intelligence,
            demeanor=demeanor,
            weirdness=weirdness,
            starting_weapon=starting_weapon,
            num_ready_slots=num_ready_slots,
            speed=speed,
        )

        # The player can always open doors (click-to-walk routes through them).
        self.can_open_doors = True

        # Same text/display hooks as NPCs; set by real game creation once
        # character creation exists, left optional for generic test PCs.
        self.identity: NPCIdentity | None = identity
        self.character_presentation: CharacterPresentationProfile | None = (
            character_presentation
        )

        # Give player starting energy so they can act immediately on game start.
        # NPCs don't need this - they get energy from on_player_action() before acting.
        self.energy.accumulated_energy = float(self.energy.speed)

    def get_next_action(self, controller: Controller) -> GameIntent | None:
        """Return the player's next action, prioritizing direct input."""

        if controller.turn_manager.has_pending_actions():
            # Manual input cancels any active plan
            controller.stop_plan(self)
            return controller.turn_manager.dequeue_player_action()

        # Active plans are handled by TurnManager._get_intent_from_plan()
        return None


class NPC(Character):
    """An NPC or monster with full capabilities.

    NPCs have stats, health, inventory, and visual effects. They have AI, can
    fight, carry items, and participate fully in the simulation.

    Type-safe wrapper - guarantees certain components exist. All the actual
    functionality still comes from the components.
    """

    ai: AIComponent  # ty: ignore[incompatible-mutable-override]

    def __init__(
        self,
        x: int,
        y: int,
        ch: str,
        color: colors.Color,
        name: str,
        game_world: GameWorld | None = None,
        strength: int = 0,
        toughness: int = 0,
        agility: int = 0,
        observation: int = 0,
        intelligence: int = 0,
        demeanor: int = 0,
        weirdness: int = 0,
        starting_weapon: Item | None = None,
        num_ready_slots: int = 2,
        speed: int = DEFAULT_ACTOR_SPEED,
        can_open_doors: bool = False,
        ai: AIComponent | None = None,
        personality: PersonalityComponent | None = None,
        identity: NPCIdentity | None = None,
        character_presentation: CharacterPresentationProfile | None = None,
        critter_preset: QuadrupedPreset | None = None,
        **kwargs,
    ) -> None:
        """Instantiate NPC.

        Args:
            x, y: Starting position
            ch: Character to display
            color: Display color
            name: Character name
            game_world: World to exist in
            strength, toughness, etc.: Ability scores
            starting_weapon: Initial equipped weapon
            num_ready_slots: The number of ready slots this character should have
            speed: Action speed (higher = more frequent actions)
            can_open_doors: Whether this NPC can open closed doors during
                pathfinding. Humanoid NPCs should be True, animals/creatures
                should be False.
            ai: Optional pre-configured AI component. When omitted, a default
                AIComponent is created.
            personality: Optional OCEAN personality traits. When omitted, an
                average-in-every-trait PersonalityComponent is used, so utility
                scoring stays neutral for NPCs spawned without a type.
            identity: Optional dialogue identity. When omitted, text systems
                should fall back to neutral naming rather than pronouns.
            character_presentation: Optional visual presentation profile for
                procedural humanoid sprites. It has no gameplay effect.
            **kwargs: Additional Actor parameters
        """
        super().__init__(
            x=x,
            y=y,
            ch=ch,
            color=color,
            name=name,
            game_world=game_world,
            strength=strength,
            toughness=toughness,
            agility=agility,
            observation=observation,
            intelligence=intelligence,
            demeanor=demeanor,
            weirdness=weirdness,
            ai=ai if ai is not None else AIComponent(),
            starting_weapon=starting_weapon,
            num_ready_slots=num_ready_slots,
            speed=speed,
            **kwargs,
        )

        # Type narrowing: NPC always has AI.
        self.ai: AIComponent

        # OCEAN personality traits. Stable per-NPC tendencies that bias utility
        # scoring so two NPCs of the same type at the same disposition still
        # behave differently. Defaults to all-average when unspecified.
        self.personality: PersonalityComponent = personality or PersonalityComponent()

        # Dialogue identity and independent visual presentation. Pronoun logic
        # should use identity; sprite generation may use presentation.
        self.identity: NPCIdentity | None = identity
        self.character_presentation: CharacterPresentationProfile | None = (
            character_presentation
        )

        # Whether this NPC can plan routes through closed doors and open them.
        # Humanoid NPCs can open doors; animals and creatures cannot.
        self.can_open_doors = can_open_doors

        # Opt-in to procedural quadruped sprites. None means glyph rendering; a
        # species preset means the controller generates a critter pose set for
        # this actor and packs it into the atlas.
        self.critter_preset: QuadrupedPreset | None = critter_preset

        # Social needs (NUBS 6): unmet wants that drive help-seeking. Empty for
        # most NPCs; populated by the dev console or a future need-generation
        # system. The most urgent need feeds RequestHelp scoring.
        self.needs: list[Need] = []

        # Offers (NUBS 7): things this NPC can provide, surfaced in conversation
        # under the Request/Trade verbs. Empty for most NPCs; populated by the
        # dev console or a future settlement-generation system.
        self.offers: list[Offer] = []

        # Goal system: the NPC's current multi-turn objective (flee, patrol, etc).
        # Goals sit above ActionPlans and manage behavioral state transitions.
        # The UtilityBrain scores ContinueGoalAction alongside atomic actions
        # every tick, so goals are naturally interrupted when something more
        # urgent arises.
        self.current_goal: Goal | None = None

        # Persistent presence indicator (a hovering bubble glyph). Set by the AI
        # each tick from the NPC's current state and drawn by IndicatorRenderer
        # only while the player can see this NPC. None means no indicator.
        self.indicator: IndicatorKind | None = None

        # perf_counter timestamp before which emit_bark() stays silent for this
        # NPC, so repeated triggers (bumps, shoves) don't stack speech bubbles.
        self.bark_block_until: float = 0.0

        # Daily-routine anchors, assigned during settlement generation for a
        # fraction of NPCs with the "routine" tag. home_pos is an indoor tile
        # the NPC retreats to at night; anchor_pos is a workplace elsewhere in
        # the settlement it staffs by day. Both None for NPCs without a routine
        # (creatures, hostiles, and the unanchored fraction of residents), which
        # makes RoutineAction score zero and fall back to wandering.
        self.home_pos: WorldTilePos | None = None
        self.anchor_pos: WorldTilePos | None = None
        # Per-NPC shift (in time-of-day units) applied to the workday's start
        # and end, so residents don't all migrate in lockstep. Set from
        # Conscientiousness (a conscientious NPC leaves early) plus a residual
        # random jitter by schedule_offset() during settlement generation.
        self.routine_offset: float = 0.0

    def take_damage(self, amount: int, damage_type: str = "normal") -> None:
        """Handle damage, clearing the active goal on death."""
        super().take_damage(amount, damage_type)
        if not self.health.is_alive():
            self.current_goal = None
            self.indicator = None

    def get_next_action(self, controller: Controller) -> GameIntent | None:
        """Return the next action for this NPC, including autopilot goals."""
        if not self.health.is_alive():
            return None

        autopilot_action = super().get_next_action(controller)
        if autopilot_action:
            return autopilot_action

        self.ai.update(controller)
        return self.ai.get_action(controller, self)
