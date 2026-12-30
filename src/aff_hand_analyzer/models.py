"""Data models for ArcCreate .aff parsing, geometry, handing solver, diagnostics, and ML export."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class FingerId(str, Enum):
    L0 = "L0"  # Left thumb
    R0 = "R0"  # Right thumb
    L1 = "L1"  # Left index (primary)
    R1 = "R1"  # Right index (primary)
    L2 = "L2"  # Left middle
    R2 = "R2"  # Right middle
    L3 = "L3"  # Left ring
    R3 = "R3"  # Right ring

    @property
    def hand(self) -> HandSide:
        return HandSide.L if self.value.startswith("L") else HandSide.R

    @property
    def is_primary(self) -> bool:
        return self in (FingerId.L1, FingerId.R1)

    @property
    def role_index(self) -> int:
        return int(self.value[1])


class HandSide(str, Enum):
    L = "L"
    R = "R"


class SolverMode(str, Enum):
    CHARTER = "charter"
    PLAYER = "player"


class PlayerStrategy(str, Enum):
    BALANCED = "balanced"
    MIN_MOVEMENT = "min_movement"
    MIN_JACK = "min_jack"
    MIN_CROSSHAND = "min_crosshand"


class DeviceProfile(str, Enum):
    TABLET_INDEX = "tablet_index"
    PHONE_THUMB = "phone_thumb"


class IssueSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class IssueCategory(str, Enum):
    ARC_COLOR_CONFLICT = "ARC_COLOR_CONFLICT"
    UNINTENDED_MULTIFINGER = "UNINTENDED_MULTIFINGER"
    INTENTIONAL_MULTIFINGER = "INTENTIONAL_MULTIFINGER"
    DISPLACEMENT_JACK = "DISPLACEMENT_JACK"
    HIGH_SPEED_JACK = "HIGH_SPEED_JACK"
    SEVERE_CROSSHAND_COLLISION = "SEVERE_CROSSHAND_COLLISION"
    EXCESSIVE_HAND_VELOCITY = "EXCESSIVE_HAND_VELOCITY"
    ARC_LOCK_SWAP_RISK = "ARC_LOCK_SWAP_RISK"
    MINE_COLLISION_RISK = "MINE_COLLISION_RISK"
    HANDING_AMBIGUITY = "HANDING_AMBIGUITY"
    CHARTER_PLAYER_DIVERGENCE = "CHARTER_PLAYER_DIVERGENCE"
    JUDGEMENT_MODIFIER_NOTICE = "JUDGEMENT_MODIFIER_NOTICE"


# ---------------------------------------------------------------------------
# Raw / Parsed AFF Models
# ---------------------------------------------------------------------------


class TimingGroupProperties(BaseModel):
    group_id: int
    name: str | None = None
    noinput: bool = False
    autoplay: bool = False
    noclip: bool = False
    noheightindicator: bool = False
    nohead: bool = False
    noarccap: bool = False
    noshadow: bool = False
    noconnection: bool = False
    fadingholds: bool = False
    ignoremirror: bool = False
    sloppyjudge: bool = False
    earlyjudge: bool = False
    anglex: float = 0.0
    angley: float = 0.0
    arcresolution: float = 1.0
    droprate: float | None = None
    judgeoffsetx: float = 0.0
    judgeoffsety: float = 0.0
    judgeoffsetz: float = 0.0
    judgesizex: float = 1.0
    judgesizey: float = 1.0
    side: str | None = None
    judgement_maps: dict[str, str] = Field(default_factory=dict)
    raw_flags: list[str] = Field(default_factory=list)

    @property
    def is_judged(self) -> bool:
        return not self.noinput and not self.autoplay

    @property
    def is_mine_group(self) -> bool:
        return self.judgement_maps.get("max") in {"miss", "missearly", "misslate"}

    @property
    def has_judgement_offset_or_size_override(self) -> bool:
        return (
            self.judgeoffsetx != 0.0
            or self.judgeoffsety != 0.0
            or self.judgeoffsetz != 0.0
            or self.judgesizex != 1.0
            or self.judgesizey != 1.0
        )


class TimingEvent(BaseModel):
    timing: int
    bpm: float
    divisor: float
    timing_group: int = 0
    line: int = 0


class TapNote(BaseModel):
    note_id: str
    timing: int
    lane: float
    timing_group: int = 0
    line: int = 0


class HoldNote(BaseModel):
    note_id: str
    timing: int
    end_timing: int
    lane: float
    timing_group: int = 0
    line: int = 0


class ArcTapNote(BaseModel):
    note_id: str
    timing: int
    width: float = 1.0
    parent_arc_id: str
    timing_group: int = 0
    line: int = 0
    arc_x: float
    arc_y: float


class ArcNote(BaseModel):
    note_id: str
    timing: int
    end_timing: int
    x_start: float
    x_end: float
    line_type: str
    y_start: float
    y_end: float
    color: int
    sfx: str = "none"
    is_trace: bool = False
    arc_resolution: float = 1.0
    arctaps: list[ArcTapNote] = Field(default_factory=list)
    timing_group: int = 0
    line: int = 0
    chain_id: str | None = None


class CameraEvent(BaseModel):
    timing: int
    move_x: float
    move_y: float
    move_z: float
    rot_x: float
    rot_y: float
    rot_z: float
    camera_type: str
    duration: int
    timing_group: int = 0
    line: int = 0


class SceneControlEvent(BaseModel):
    timing: int
    sc_type: str
    args: list[Any] = Field(default_factory=list)
    timing_group: int = 0
    line: int = 0


class ParseWarning(BaseModel):
    line: int
    message: str
    raw_line: str = ""


class AffChart(BaseModel):
    audio_offset: int = 0
    timing_point_density_factor: float = 1.0
    timing_groups: dict[int, TimingGroupProperties] = Field(
        default_factory=lambda: {0: TimingGroupProperties(group_id=0)}
    )
    timings: list[TimingEvent] = Field(default_factory=list)
    taps: list[TapNote] = Field(default_factory=list)
    holds: list[HoldNote] = Field(default_factory=list)
    arcs: list[ArcNote] = Field(default_factory=list)
    cameras: list[CameraEvent] = Field(default_factory=list)
    scenecontrols: list[SceneControlEvent] = Field(default_factory=list)
    warnings: list[ParseWarning] = Field(default_factory=list)
    raw_lines: list[str] = Field(default_factory=list, exclude=True)
    source_path: str | None = None


# ---------------------------------------------------------------------------
# Geometry & Solver Abstractions
# ---------------------------------------------------------------------------


class ArcChain(BaseModel):
    chain_id: str
    color: int
    timing_group: int
    start_timing: int
    end_timing: int
    segment_ids: list[str]
    segments: list[ArcNote]
    lines: list[int]


class PlayableObject(BaseModel):
    obj_id: str
    kind: Literal["tap", "hold", "arc_chain", "arctap"]
    timing: int
    end_timing: int
    nx: float
    ny: float
    end_nx: float
    end_ny: float
    timing_group: int
    source_line: int
    arc_color: int | None = None
    chain_id: str | None = None
    lane: float | None = None
    is_long: bool = False
    width: float = 1.0


class MineZone(BaseModel):
    mine_id: str
    kind: Literal["tap", "hold", "arc", "arctap"]
    timing: int
    end_timing: int
    nx: float
    ny: float
    timing_group: int
    source_line: int


# ---------------------------------------------------------------------------
# Cost, Handing Solution & Diagnostics Models
# ---------------------------------------------------------------------------


class CostBreakdown(BaseModel):
    movement: float = 0.0
    jack: float = 0.0
    crosshand: float = 0.0
    hand_span: float = 0.0
    multifinger: float = 0.0
    arc_color: float = 0.0
    arc_lock: float = 0.0
    mine_proximity: float = 0.0
    home_bias: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.movement
            + self.jack
            + self.crosshand
            + self.hand_span
            + self.multifinger
            + self.arc_color
            + self.arc_lock
            + self.mine_proximity
            + self.home_bias
        )

    @property
    def ergonomic_total(self) -> float:
        return (
            self.movement
            + self.jack
            + self.crosshand
            + self.hand_span
            + self.multifinger
            + self.arc_lock
            + self.mine_proximity
            + self.home_bias
        )

    def __add__(self, other: CostBreakdown) -> CostBreakdown:
        return CostBreakdown(
            movement=self.movement + other.movement,
            jack=self.jack + other.jack,
            crosshand=self.crosshand + other.crosshand,
            hand_span=self.hand_span + other.hand_span,
            multifinger=self.multifinger + other.multifinger,
            arc_color=self.arc_color + other.arc_color,
            arc_lock=self.arc_lock + other.arc_lock,
            mine_proximity=self.mine_proximity + other.mine_proximity,
            home_bias=self.home_bias + other.home_bias,
        )


class NoteAssignment(BaseModel):
    note_id: str
    note_kind: str
    source_line: int
    timing: int
    end_timing: int
    nx: float
    ny: float
    end_nx: float
    end_ny: float
    finger: FingerId
    hand: HandSide
    is_multifinger: bool = False
    concurrent_fingers: int = 1
    is_crosshand: bool = False
    crosshand_depth: float = 0.0
    finger_velocity: float = 0.0
    is_alternating: bool = False
    is_ambiguous: bool = False
    handover_finger: FingerId | None = None
    handover_timing: int | None = None
    arc_color: int | None = None
    chain_id: str | None = None
    cost: CostBreakdown = Field(default_factory=CostBreakdown)


class SolvedPath(BaseModel):
    mode: SolverMode
    rank: int
    total_cost: float
    ergonomic_cost: float = 0.0
    player_strategy: PlayerStrategy | None = None
    assignments: dict[str, NoteAssignment] = Field(default_factory=dict)
    ordered_assignments: list[NoteAssignment] = Field(default_factory=list)
    slice_costs: list[tuple[int, float]] = Field(default_factory=list)


class Suggestion(BaseModel):
    target: Literal["charter", "player"]
    action_type: Literal[
        "swap_arc_color",
        "neutralize_arc_color",
        "shift_lane",
        "trim_hold_tail",
        "flip_lead_hand",
        "cross_color_grab",
        "early_release",
        "tactical_multifinger",
    ]
    summary_zh: str
    aff_line: int | None = None
    original_aff_snippet: str | None = None
    suggested_aff_snippet: str | None = None
    cost_before: float
    cost_after: float
    cost_reduction_pct: float


class AuditIssue(BaseModel):
    issue_id: str
    severity: IssueSeverity
    category: IssueCategory
    start_timing: int
    end_timing: int
    bar_beat_label: str
    note_ids: list[str] = Field(default_factory=list)
    line_numbers: list[int] = Field(default_factory=list)
    cost_spike: float = 0.0
    cost_breakdown: CostBreakdown = Field(default_factory=CostBreakdown)
    message_zh: str
    suggestions: list[Suggestion] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# ML Feature & Report Models
# ---------------------------------------------------------------------------


class MLNoteRecord(BaseModel):
    chart_id: str
    note_index: int
    note_id: str
    note_kind: str
    timing_group: int
    timing: int
    end_timing: int
    duration_ms: int
    nx: float
    ny: float
    end_nx: float
    end_ny: float
    lane: float | None = None
    arc_color: int | None = None
    chain_id: str | None = None
    source_line: int
    bpm: float
    effective_scroll_bpm: float
    bar_index: int
    beat: float
    beat_phase_sin: float
    beat_phase_cos: float
    dt_prev_any_ms: int | None = None
    dt_prev_same_finger_ms: int | None = None
    dt_prev_other_hand_ms: int | None = None
    assigned_finger: FingerId
    assigned_hand: HandSide
    is_multifinger: bool
    concurrent_fingers: int
    is_crosshand: bool
    crosshand_depth: float
    finger_velocity: float
    is_alternating: bool
    is_ambiguous: bool = False
    handover_finger: FingerId | None = None
    handover_timing: int | None = None
    cost_movement: float
    cost_jack: float
    cost_crosshand: float
    cost_hand_span: float
    cost_multifinger: float
    cost_arc_color: float
    cost_arc_lock: float
    cost_mine_proximity: float
    cost_home_bias: float
    cost_total: float
    cost_ergonomic: float
    player_optimal_finger: FingerId | None = None
    matches_player_optimal: bool | None = None
    issue_flags: list[str] = Field(default_factory=list)


class MLChartSummary(BaseModel):
    chart_id: str
    device_profile: DeviceProfile
    total_raw_taps: int
    total_raw_holds: int
    total_raw_arcs: int
    total_raw_arctaps: int
    total_playable_objects: int
    excluded_noinput_notes: int
    mine_notes: int
    duration_ms: int
    nps_mean: float
    nps_p95: float
    nps_peak_1s: float
    alternation_ratio: float
    crosshand_ratio: float
    multifinger_ratio: float
    arc_color_compliance_rate: float
    ambiguous_note_ratio: float = 0.0
    charter_player_alignment_rate: float | None = None
    ergonomic_cost_mean: float
    ergonomic_cost_p95: float
    ergonomic_cost_max: float
    issue_counts_by_category: dict[str, int] = Field(default_factory=dict)
    flow_quality_score: float


class AnalysisReport(BaseModel):
    chart_id: str
    source_path: str | None = None
    device_profile: DeviceProfile
    charter_paths: list[SolvedPath] = Field(default_factory=list)
    player_paths: list[SolvedPath] = Field(default_factory=list)
    player_strategy_paths: dict[str, list[SolvedPath]] = Field(default_factory=dict)
    issues: list[AuditIssue] = Field(default_factory=list)
    summary: MLChartSummary
    parse_warnings: list[ParseWarning] = Field(default_factory=list)


class ChartFilterConfig(BaseModel):
    min_flow_quality_score: float = 0.0
    max_error_issues: int | None = None
    max_warning_issues: int | None = None
    require_two_finger: bool = False
    min_playable_notes: int = 4


class MLSequenceWindow(BaseModel):
    window_id: str
    chart_id: str
    split: Literal["train", "val", "test"]
    start_note_index: int
    length: int
    window_size: int
    chart_flow_score: float
    window_ergonomic_mean: float
    is_two_finger_window: bool
    features: list[list[float]]
    hand_labels: list[int]
    finger_labels: list[int]
    multifinger_labels: list[int]
    ergonomic_costs: list[float]
    attention_mask: list[int]


class MLDatasetManifest(BaseModel):
    feature_names: list[str]
    hand_vocab: dict[str, int] = Field(default_factory=lambda: {"L": 0, "R": 1})
    finger_vocab: dict[str, int] = Field(
        default_factory=lambda: {
            "L0": 0,
            "R0": 1,
            "L1": 2,
            "R1": 3,
            "L2": 4,
            "R2": 5,
            "L3": 6,
            "R3": 7,
        }
    )
    pad_label_ignore_index: int = -100
    window_size: int
    stride: int
    padded: bool
    filter_config: ChartFilterConfig
    total_charts_scanned: int
    accepted_charts: int
    rejected_charts: dict[str, str] = Field(default_factory=dict)
    split_chart_counts: dict[str, int] = Field(default_factory=dict)
    split_window_counts: dict[str, int] = Field(default_factory=dict)
    total_notes_accepted: int
    hand_balance_left_ratio: float
    multifinger_note_ratio: float
    feature_mean: list[float]
    feature_std: list[float]

