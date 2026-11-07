"""Tool settings persisted at ``<backup_root>/settings.json``.

One versioned JSON file for user-tunable claude-swap preferences, written
atomically with the backup dir's 0600/0700 modes. v1 carries the
``autoswitch`` and ``ui`` sections; other sections can be added additively.
Unknown keys (future fields, other tools' experiments) survive a round trip.

Reading is forgiving — a missing or corrupt file yields defaults with a logged
warning, never a crash — so a bad hand edit degrades to default behavior.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from claude_swap.exceptions import ConfigError
from claude_swap.fsutil import replace_with_retry

SETTINGS_SCHEMA_VERSION = 1
SETTINGS_FILENAME = "settings.json"

_logger = logging.getLogger("claude-swap")


@dataclass(frozen=True)
class AutoSwitchSettings:
    """Policy knobs for the auto-switch engine (``cswap auto``).

    ``threshold`` is binding-window utilization (max of the 5h/7d percentages):
    at or above it the engine looks for a better account. 90 rather than 95
    leaves margin for the macOS ~30s Keychain pickup tail and for heavy
    subagent turns burning past the mark before a swap lands. A proactive
    candidate must itself sit below the threshold (never land somewhere that
    re-triggers next tick) and beat the active account's utilization by at
    least ``hysteresis_pct``, so two accounts hovering at the line never
    ping-pong while a strictly better account is always taken.
    """

    threshold: float = 90.0
    interval_seconds: float = 60.0
    cooldown_seconds: float = 300.0
    hysteresis_pct: float = 10.0
    # "best" (most headroom), "consume-first" (soonest weekly reset), or
    # "runway" (most weekly headroom per day until that headroom resets).
    strategy: str = "best"
    include_api_key_accounts: bool = False
    unhealthy_ticks: int = 3
    # Comma-separated model display name(s) (e.g. "Fable" or "Fable,Opus"),
    # or "all" for every scoped window an account reports. Each named model's
    # per-model weekly limit is folded into the binding window, so the engine
    # switches off an account whose model quota is exhausted even while its
    # 5h/7d windows still have headroom. None = account-wide 5h/7d only
    # (default).
    model: str | None = None
    # Account-wide windows the decision reads: "5h,7d" (default, both) or
    # "5h" (ignore the weekly window). With "5h", a 7-day figure short of
    # exhaustion can no longer evict an account whose 5-hour window still has
    # room, nor rule one out as a landing target. A window at
    # ``oauth.WINDOW_EXHAUSTED_PCT`` is still honoured either way: at 100% the
    # weekly limit blocks requests exactly like the 5-hour one.
    windows: str = "5h,7d"
    # Per-window switch limits, e.g. "5h:90,7d:97": a window named here
    # is judged against its own percentage instead of ``threshold``, so a
    # weekly quota can be allowed to run closer to its ceiling than a
    # 5-hour one. Empty (the default) leaves every window on
    # ``threshold``. A window at ``oauth.WINDOW_EXHAUSTED_PCT`` blocks
    # whatever is configured here.
    window_thresholds: str = ""
    # Relative capacity per account slot, e.g. "6:5" when slot 6 is a seat
    # holding five times what the others hold. Percentages are reported
    # against each account's own limit, so without this a point of a large
    # seat and a point of a small one compare as equal, which they are not.
    # A weight also scales that slot's switch limits (oauth.scaled_limit), so
    # the reserve above a limit stays the same amount of work on every seat:
    # 6:5 moves slot 6's 5h:92 to 98. An entry overrides the seat tier read
    # from the slot's stored profile (claude_swap.seats), and follows its
    # account when the account is removed, swapped or moved
    # (retarget_account_weights). Unlisted slots weigh what their tier says,
    # else 1.
    account_weights: str = ""
    # How far ahead a candidate must be before `runway` moves below the
    # threshold, as a multiple of what the active account sustains. A ratio
    # rather than points so the return trip cannot qualify on a small edge;
    # 1.0 would move on any improvement and flap between near-equal
    # accounts. Read only by the `runway` strategy.
    runway_margin: float = 2.0
    # How many points of a 5-hour window one point of a weekly window is worth.
    # The two windows meter the same tokens against different totals, so a
    # percentage of one is not a percentage of the other, and a reserve of "3"
    # on a week is far more work than a reserve of "3" on a five-hour window.
    # Measurable directly: while an account is active both windows rise, and
    # the ratio of the two slopes is this number.
    window_ratio: float = 8.5
    # Points of a 5-hour window consumed per minute under load, used only to
    # ask whether a reserve can carry the session until the next account
    # returns to rotation. Nothing else depends on it.
    burn_rate: float = 0.8
    # How close two accounts' runway must be to count as tied, as a fraction.
    # Within the band the account whose 5-hour window has not started is
    # preferred, which starts its clock and pins its next refresh earlier.
    # Priming is only ever a by-product of routing real work, so it is a
    # tie-break: outside the band the weekly budget decides, being the resource
    # that costs days rather than hours when it runs out. 0 disables it.
    runway_tie_band: float = 0.10
    # Move to an account whose 5-hour window has not started, purely to start
    # it, when no other move is due. A window opens on the first inference
    # request and resets five hours later, so an idle clock schedules no
    # refresh at all; starting it costs a few minutes of that account's weekly
    # quota and buys the fleet a refresh it would not otherwise have. Each
    # account can only be primed once per window, since it is no longer idle
    # afterwards, so the cost is bounded and self-limiting.
    prime_idle_clocks: bool = False
    # How long to stay on an account moved to purely to start its 5-hour
    # window. The engine cannot cause a request: it hands the credential over
    # and the window opens when the client next calls, which takes longer than
    # a tick. Measured, a 16-second visit started nothing across two attempts
    # while five-minute visits started four out of four. Too short wastes the
    # switch; too long spends the window it just opened.
    prime_hold_seconds: float = 90.0
    # Prime only while something is working. A window opens on a request, so a
    # visit made while nothing is sending requests starts nothing and costs two
    # switches. Measured over a week: visits made when no account's 5-hour
    # usage had risen in the previous 10 minutes opened a window 14% of the
    # time (32 of 229); visits made after a rise of at least 0.5 points a
    # minute opened one 97% of the time (118 of 122). The rate is in points of
    # a 1x seat per minute, over two readings of the same window; 0 primes
    # regardless.
    prime_min_burn: float = 0.5
    # How recent that rise must be, in minutes.
    prime_activity_minutes: float = 10.0
    # The least work, in minutes at the fleet's pace over the last hour (every
    # account's 5-hour usage added up, floored at ``burn_rate``), an account
    # must be able to take to be moved to. Measured on 2026-10-10, an optional
    # runway move landed on a 5x seat at 94% of its 98% limit: under its limit,
    # so eligible, but holding about four minutes of work at the 3.4 points a
    # minute of that hour. An optional move skips an account short of this; a
    # forced one ranks such accounts last, by the most work they can take. An
    # hour rather than the last two readings, which right after a switch
    # measure a burst (6.1 against 2.4 a minute on 2026-10-13). An account with
    # at least 20 percentage points of its own window left is enough whatever
    # the pace (autoswitch.LANDING_ROOM_ENOUGH_PCT). 0 turns it off.
    landing_min_minutes: float = 10.0
    # Spend a 5-hour window that is about to reset before the capacity in it
    # is lost. A window's unused quota is gone at its reset, while the active
    # account's own window keeps whatever is not spent until its later reset,
    # so working on the expiring one first adds capacity rather than moving it.
    # Read only by the `runway` strategy, below the threshold.
    spend_expiring_windows: bool = True
    # How close to its reset a window must be to count as expiring, in minutes.
    expiry_horizon_minutes: float = 60.0
    # The least work, in minutes at ``burn_rate``, a move must be able to
    # spend before the window resets or reaches its limit to be worth a switch.
    expiry_min_work_minutes: float = 10.0
    # Spending an expiring window costs that account weekly quota, so only an
    # account whose weekly window is under this percentage qualifies.
    expiry_weekly_max: float = 60.0


@dataclass(frozen=True)
class UiSettings:
    """Appearance preferences (``ui`` section). ``theme`` selects the TUI/CLI
    color theme; ``auto`` follows terminal-background detection."""

    theme: str = "auto"


_SECTION_DEFAULT_SOURCES = {"autoswitch": AutoSwitchSettings, "ui": UiSettings}


@dataclass(frozen=True)
class SettingSpec:
    """Metadata for one user-tunable settings.json key.

    Single source of truth for bounds/choices: both the lenient clamp on load
    (`_clamped`) and the strict validation in `cswap config set`
    (`parse_setting_value`) read from here, so the two can't drift.
    """

    section: str  # top-level JSON section ("autoswitch", "ui")
    json_key: str  # camelCase key inside the section
    field: str  # snake_case AutoSwitchSettings field
    kind: str  # "float" | "int" | "bool" | "choice"
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str, ...] = ()
    help: str = ""

    @property
    def dotted(self) -> str:
        return f"{self.section}.{self.json_key}"

    @property
    def default(self):
        return getattr(_SECTION_DEFAULT_SOURCES[self.section](), self.field)


# settings.json uses camelCase (matching the repo's other JSON artifacts);
# dataclass fields stay snake_case.
SETTING_SPECS: dict[str, SettingSpec] = {
    spec.dotted: spec
    for spec in (
        SettingSpec(
            "autoswitch", "threshold", "threshold", "float", 50.0, 99.9,
            help="Switch when the binding 5h/7d window reaches this pct",
        ),
        SettingSpec(
            "autoswitch", "intervalSeconds", "interval_seconds", "float", 15.0, 3600.0,
            help="Poll interval for the cswap auto loop, in seconds",
        ),
        SettingSpec(
            "autoswitch", "cooldownSeconds", "cooldown_seconds", "float", 0.0, 86400.0,
            help="Minimum seconds between proactive switches",
        ),
        SettingSpec(
            "autoswitch", "hysteresisPct", "hysteresis_pct", "float", 0.0, 50.0,
            help="A target must beat the active account by this many pct",
        ),
        SettingSpec(
            "autoswitch", "strategy", "strategy", "choice",
            choices=("best", "consume-first", "runway"),
            help="How auto-switch picks the target account",
        ),
        SettingSpec(
            "autoswitch", "includeApiKeyAccounts", "include_api_key_accounts", "bool",
            help="Allow rotating onto managed API-key accounts (bill per token)",
        ),
        SettingSpec(
            "autoswitch", "unhealthyTicks", "unhealthy_ticks", "int", 1, 100,
            help="Consecutive failed polls before an account is unhealthy",
        ),
        SettingSpec(
            "autoswitch", "model", "model", "string",
            help="Also switch on these models' weekly limits (e.g. Fable, Fable,Opus, or all)",
        ),
        SettingSpec(
            "autoswitch", "windows", "windows", "choice",
            choices=("5h,7d", "5h"),
            help="Account-wide windows the switch decision reads",
        ),
        SettingSpec(
            "autoswitch", "windowThresholds", "window_thresholds", "string",
            help="Per-window switch limits, e.g. 5h:90,7d:97 (blank = threshold)",
        ),
        SettingSpec(
            "autoswitch", "accountWeights", "account_weights", "string",
            help="Seat capacity per slot, e.g. 6:5; scales runway and switch limits",
        ),
        SettingSpec(
            "autoswitch", "runwayMargin", "runway_margin", "float", 1.05, 10.0,
            help="How many times the active account's runway a candidate needs",
        ),
        SettingSpec(
            "autoswitch", "windowRatio", "window_ratio", "float", 1.0, 100.0,
            help="5h points per weekly point, so reserves compare in one unit",
        ),
        SettingSpec(
            "autoswitch", "burnRate", "burn_rate", "float", 0.01, 100.0,
            help="5h points consumed per minute, for bridging a rotation gap",
        ),
        SettingSpec(
            "autoswitch", "runwayTieBand", "runway_tie_band", "float", 0.0, 0.5,
            help="Runway within this fraction counts as tied; prefers an unstarted 5h clock",
        ),
        SettingSpec(
            "autoswitch", "primeIdleClocks", "prime_idle_clocks", "bool",
            help="When nothing else is due, move to an idle 5h clock to start it",
        ),
        SettingSpec(
            "autoswitch", "primeHoldSeconds", "prime_hold_seconds", "float", 0.0, 600.0,
            help="Seconds to stay on a primed account so the client can pick it up",
        ),
        SettingSpec(
            "autoswitch", "landingMinMinutes", "landing_min_minutes", "float", 0.0, 120.0,
            help="Only move to an account that can take this many minutes at the last hour's pace",
        ),
        SettingSpec(
            "autoswitch", "primeMinBurn", "prime_min_burn", "float", 0.0, 100.0,
            help="Prime only after 5h usage rose this fast (points/min); 0 primes regardless",
        ),
        SettingSpec(
            "autoswitch", "primeActivityMinutes", "prime_activity_minutes", "float", 1.0, 120.0,
            help="How recent that rise in 5h usage must be, in minutes",
        ),
        SettingSpec(
            "autoswitch", "spendExpiringWindows", "spend_expiring_windows", "bool",
            help="Below the threshold, use a 5h window about to reset before its quota is lost",
        ),
        SettingSpec(
            "autoswitch", "expiryHorizonMinutes", "expiry_horizon_minutes", "float", 5.0, 300.0,
            help="Minutes before its reset a 5h window counts as expiring",
        ),
        SettingSpec(
            "autoswitch", "expiryMinWorkMinutes", "expiry_min_work_minutes", "float", 0.0, 120.0,
            help="Least work (minutes at burnRate) an expiring window must still hold",
        ),
        SettingSpec(
            "autoswitch", "expiryWeeklyMax", "expiry_weekly_max", "float", 0.0, 100.0,
            help="Only spend an expiring window on an account whose weekly pct is below this",
        ),
        SettingSpec(
            "ui", "theme", "theme", "choice", choices=("dark", "light", "auto"),
            help="Color theme; auto follows the terminal background",
        ),
    )
}

_AUTOSWITCH_KEYS: dict[str, str] = {
    spec.field: spec.json_key
    for spec in SETTING_SPECS.values()
    if spec.section == "autoswitch"
}


def settings_path(backup_root: Path) -> Path:
    return backup_root / SETTINGS_FILENAME


def parse_model_names(value: str | None) -> tuple[str, ...]:
    """Split a comma-separated model list, trimmed and case-insensitively
    deduped (first spelling wins). Shared by the auto engine and the manual
    switch strategies so both read ``autoswitch.model`` identically."""
    if not value:
        return ()
    seen: dict[str, str] = {}
    for part in value.split(","):
        name = part.strip()
        if name and name.lower() not in seen:
            seen[name.lower()] = name
    return tuple(seen.values())


def parse_window_labels(value: str | None) -> frozenset[str]:
    """Split ``autoswitch.windows`` into decision window labels.

    Mirrors :func:`parse_model_names`: comma-separated, trimmed, deduped. An
    empty or unrecognised value yields both windows, so a bad hand edit
    degrades to the default behaviour rather than silently narrowing the
    decision.
    """
    known = {"5h", "7d"}
    if not value:
        return frozenset(known)
    labels = {part.strip().lower() for part in value.split(",")}
    selected = labels & known
    return frozenset(selected) if selected else frozenset(known)


def parse_window_thresholds(value: str | None) -> dict[str, float]:
    """Split ``autoswitch.windowThresholds`` into ``{label: pct}``.

    Accepts "5h:90,7d:97" and per-model names ("Fable:95"); labels are
    lowercased so lookups match however the window was spelled. A pair
    that does not parse, or names a percentage outside 1-100, is dropped
    rather than raising: a bad hand edit costs that one window its custom
    limit and leaves it on ``threshold``, which is the documented default.
    """
    limits: dict[str, float] = {}
    if not value:
        return limits
    for part in value.split(","):
        label, _, raw = part.partition(":")
        label = label.strip().lower()
        try:
            pct = float(raw.strip())
        except ValueError:
            continue
        if label and 1.0 <= pct <= 100.0:
            limits[label] = pct
    return limits


def parse_account_weights(value: str | None) -> dict[str, float]:
    """Split ``autoswitch.accountWeights`` into ``{slot: weight}``.

    Accepts "6:5,2:1". A pair that does not parse, or carries a weight that is
    not positive and finite, is dropped rather than raising: that slot then
    weighs 1, which is the documented default, and one bad pair never costs the
    others their weight.
    """
    weights: dict[str, float] = {}
    if not value:
        return weights
    for part in value.split(","):
        slot, _, raw = part.partition(":")
        slot = slot.strip()
        try:
            weight = float(raw.strip())
        except ValueError:
            continue
        if slot and weight > 0 and weight != float("inf"):
            weights[slot] = weight
    return weights


def _clamped(settings: AutoSwitchSettings) -> AutoSwitchSettings:
    """Clamp values into the SETTING_SPECS ranges; bad types → the default."""

    def num(value, default: float, lo: float, hi: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        return float(min(max(value, lo), hi))

    kwargs = {}
    for spec in SETTING_SPECS.values():
        if spec.section != "autoswitch":
            continue
        value = getattr(settings, spec.field)
        if spec.kind in ("float", "int"):
            clamped = num(value, spec.default, spec.lo, spec.hi)
            kwargs[spec.field] = int(clamped) if spec.kind == "int" else clamped
        elif spec.kind == "bool":
            kwargs[spec.field] = bool(value)
        elif spec.kind == "string":
            # A non-empty string keeps as-is; anything else reverts to default
            # (None) so a null/garbage settings.json value disables the filter.
            kwargs[spec.field] = value if isinstance(value, str) and value else spec.default
        else:  # choice
            if value not in spec.choices:
                _logger.warning(
                    "settings.json: unsupported %s %r; using %r",
                    spec.dotted, value, spec.default,
                )
                value = spec.default
            kwargs[spec.field] = value
    return AutoSwitchSettings(**kwargs)


def _read_raw(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
        _logger.warning("Could not read %s (%s); using defaults", path, e)
        return {}
    if not isinstance(raw, dict):
        _logger.warning("%s is not a JSON object; using defaults", path)
        return {}
    return raw


def load_settings(backup_root: Path) -> AutoSwitchSettings:
    """Load the autoswitch section; missing/corrupt file or fields → defaults."""
    raw = _read_raw(settings_path(backup_root))
    section = raw.get("autoswitch")
    if not isinstance(section, dict):
        return AutoSwitchSettings()
    kwargs = {}
    for field, json_key in _AUTOSWITCH_KEYS.items():
        if json_key in section:
            kwargs[field] = section[json_key]
    try:
        settings = AutoSwitchSettings(**kwargs)
    except TypeError:
        settings = AutoSwitchSettings()
    return _clamped(settings)


def load_ui_settings(backup_root: Path) -> UiSettings:
    """Load the ui section; missing/corrupt file or unknown theme → default."""
    raw = _read_raw(settings_path(backup_root))
    section = raw.get("ui")
    default = UiSettings()
    if not isinstance(section, dict):
        return default
    theme = section.get("theme", default.theme)
    if theme not in SETTING_SPECS["ui.theme"].choices:
        _logger.warning(
            "settings.json: unsupported ui.theme %r; using %r",
            theme, default.theme,
        )
        return default
    return UiSettings(theme=theme)


def save_settings(backup_root: Path, settings: AutoSwitchSettings) -> None:
    """Write the autoswitch section, preserving unknown keys and sections."""
    path = settings_path(backup_root)
    raw = _read_raw(path)
    raw["schemaVersion"] = raw.get("schemaVersion", SETTINGS_SCHEMA_VERSION)
    section = raw.get("autoswitch")
    if not isinstance(section, dict):
        section = {}
    for field, json_key in _AUTOSWITCH_KEYS.items():
        section[json_key] = getattr(settings, field)
    raw["autoswitch"] = section
    atomic_write_json(path, raw)


def setting_spec(dotted_key: str) -> SettingSpec:
    """Look up a spec by dotted key; unknown keys raise with the valid list."""
    spec = SETTING_SPECS.get(dotted_key)
    if spec is None:
        raise ConfigError(
            f"unknown setting '{dotted_key}'\n"
            f"Valid keys: {', '.join(SETTING_SPECS)}"
        )
    return spec


_BOOL_WORDS = {
    "true": True, "1": True, "yes": True,
    "false": False, "0": False, "no": False,
}


def parse_setting_value(spec: SettingSpec, raw_value: str):
    """Strictly parse a CLI-provided string for `cswap config set`.

    Unlike the forgiving clamp on load, out-of-range or mistyped values raise
    ConfigError so the user learns about the problem when setting the value,
    not by silently degraded behavior at `cswap auto` time.
    """
    if spec.kind == "bool":
        # Never bool(str): bool("false") is True.
        parsed = _BOOL_WORDS.get(raw_value.strip().lower())
        if parsed is None:
            raise ConfigError(
                f"{spec.dotted} expects true or false (or 1/0, yes/no), "
                f"got '{raw_value}'"
            )
        return parsed
    if spec.kind == "choice":
        if raw_value not in spec.choices:
            raise ConfigError(
                f"{spec.dotted} must be one of: {', '.join(spec.choices)}"
            )
        return raw_value
    if spec.kind == "string":
        value = raw_value.strip()
        if not value:
            raise ConfigError(
                f"{spec.dotted} expects a non-empty value; use "
                f"'cswap config unset {spec.dotted}' to clear it"
            )
        return value
    try:
        value = int(raw_value) if spec.kind == "int" else float(raw_value)
    except ValueError:
        noun = "an integer" if spec.kind == "int" else "a number"
        raise ConfigError(
            f"{spec.dotted} expects {noun}, got '{raw_value}'"
        ) from None
    if not spec.lo <= value <= spec.hi:
        raise ConfigError(
            f"{spec.dotted} must be between {format_setting_value(spec.lo)} "
            f"and {format_setting_value(spec.hi)}"
        )
    return value


def format_setting_value(value) -> str:
    """Render a settings value the way settings.json writes it."""
    if value is None:
        return "(none)"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _read_raw_for_write(path: Path) -> dict:
    """Raw read for the config write path: a corrupt file errors, never {}.

    ``_read_raw``'s degrade-to-defaults is right for reads, but a
    read-modify-write starting from ``{}`` would replace a malformed (and
    maybe hand-recoverable) file with a near-empty one.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"could not read {path}: {e}") from e
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise ConfigError(
            f"{path} is not valid JSON ({e}); fix or delete it before "
            "changing settings"
        ) from e
    if not isinstance(raw, dict):
        raise ConfigError(
            f"{path} is not a JSON object; fix or delete it before "
            "changing settings"
        )
    return raw


def set_setting(backup_root: Path, dotted_key: str, raw_value: str):
    """Validate and persist one key for `cswap config set`; returns the value.

    Writes only the given key (plus schemaVersion) — deliberately not
    ``save_settings``, which writes every known key and would freeze the
    current defaults into the file, pinning users to them if a later version
    changes a default. Unknown keys and sections in the file survive.
    """
    spec = setting_spec(dotted_key)
    value = parse_setting_value(spec, raw_value)
    path = settings_path(backup_root)
    raw = _read_raw_for_write(path)
    raw["schemaVersion"] = raw.get("schemaVersion", SETTINGS_SCHEMA_VERSION)
    section = raw.get(spec.section)
    if not isinstance(section, dict):
        section = {}
    section[spec.json_key] = value
    raw[spec.section] = section
    atomic_write_json(path, raw)
    return value


def unset_setting(backup_root: Path, dotted_key: str) -> bool:
    """Remove one key from settings.json; False if it wasn't set (no write)."""
    spec = setting_spec(dotted_key)
    path = settings_path(backup_root)
    raw = _read_raw_for_write(path)
    section = raw.get(spec.section)
    if not isinstance(section, dict) or spec.json_key not in section:
        return False
    raw["schemaVersion"] = raw.get("schemaVersion", SETTINGS_SCHEMA_VERSION)
    del section[spec.json_key]
    if not section:
        del raw[spec.section]
    atomic_write_json(path, raw)
    return True


def retarget_account_weights(
    backup_root: Path, moves: dict[str, str | None]
) -> str | None:
    """Keep ``autoswitch.accountWeights`` on the accounts it was written for.

    A weight describes the seat of the account in a slot, and slot numbers are
    reused: ``add`` fills from the highest number, ``swap`` and ``move``
    renumber. ``moves`` maps an old slot to its account's new slot, or to None
    when the account was removed, whose entry is then dropped. Entries for
    every other slot are kept as written, so is an unparsable one. Writes only
    this key, like :func:`set_setting`, and removes it when nothing is left.

    Returns the new value ("" when the key was removed) when the setting
    changed, or None when it did not, in which case nothing is written.
    """
    path = settings_path(backup_root)
    raw = _read_raw_for_write(path)
    section = raw.get("autoswitch")
    value = section.get("accountWeights") if isinstance(section, dict) else None
    if not isinstance(value, str) or not value.strip():
        return None
    kept: list[str] = []
    changed = False
    for part in value.split(","):
        slot, sep, weight = part.partition(":")
        if sep and slot.strip() in moves:
            changed = True
            target = moves[slot.strip()]
            if target is None:
                continue
            part = f"{target}:{weight.strip()}"
        if part.strip():
            kept.append(part.strip())
    if not changed:
        return None
    new_value = ",".join(kept)
    raw["schemaVersion"] = raw.get("schemaVersion", SETTINGS_SCHEMA_VERSION)
    if new_value:
        section["accountWeights"] = new_value
    else:
        del section["accountWeights"]
        if not section:
            del raw["autoswitch"]
    atomic_write_json(path, raw)
    return new_value


def effective_settings(backup_root: Path) -> list[tuple[SettingSpec, object, bool]]:
    """(spec, effective value, explicitly set?) per key, in registry order.

    "Set" means the key is present in the raw file — an explicit value equal
    to the default still counts — so `cswap config`'s "(default)" marker
    reflects the file, not value equality.
    """
    raw = _read_raw(settings_path(backup_root))
    loaded = {
        "autoswitch": load_settings(backup_root),
        "ui": load_ui_settings(backup_root),
    }
    rows = []
    for spec in SETTING_SPECS.values():
        section = raw.get(spec.section)
        is_set = isinstance(section, dict) and spec.json_key in section
        rows.append((spec, getattr(loaded[spec.section], spec.field), is_set))
    return rows


def merged_with_cli(settings: AutoSwitchSettings, args) -> AutoSwitchSettings:
    """Overlay non-None CLI overrides (argparse Namespace) onto settings."""
    overrides = {}
    for attr, field in (
        ("threshold", "threshold"),
        ("interval", "interval_seconds"),
        ("cooldown", "cooldown_seconds"),
        ("include_api_key_accounts", "include_api_key_accounts"),
        ("model", "model"),
        ("strategy", "strategy"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            overrides[field] = value
    if not overrides:
        return settings
    return _clamped(dataclasses.replace(settings, **overrides))


def live_settings(backup_root: Path, args=None):
    """A callable returning the current settings, re-read when the file changes.

    The auto engine captures its settings once, so every knob except the ones
    resolved per tick needs a restart to take effect. Passing this as
    ``settings_provider`` removes that distinction: the engine asks on each
    tick and gets whatever settings.json now says, with any CLI overrides laid
    back over the top so a flag still beats the file.

    Keyed on the file's mtime, so an unchanged file costs one stat rather than
    a parse, and a value the loader warns about is not re-warned every tick.
    Any failure to read returns the last good settings: a half-written file
    must not change a running policy.
    """
    cache: dict = {"stamp": None, "value": None}

    def provider() -> AutoSwitchSettings:
        try:
            stamp = settings_path(backup_root).stat().st_mtime_ns
        except OSError:
            stamp = None
        if cache["value"] is not None and stamp == cache["stamp"]:
            return cache["value"]
        try:
            value = load_settings(backup_root)
            if args is not None:
                value = merged_with_cli(value, args)
        except Exception:
            if cache["value"] is not None:
                return cache["value"]
            value = AutoSwitchSettings()
        cache["stamp"], cache["value"] = stamp, value
        return value

    return provider


def atomic_write_json(path: Path, data: dict) -> None:
    """Atomically write JSON with the backup dir's 0600/0700 modes.

    Shared by settings.json and the autoswitch state file (and any future
    machine-local state files beside them).

    **Writes THROUGH a symlink, never over it.** A rename swaps a directory
    ENTRY and does not follow links, so renaming onto a symlinked path
    DETACHES the link: the write succeeds, the content is right, and the
    link target silently stops receiving updates — until something restores
    the link (a dotfiles deploy), taking every change written since with
    it. Same shape as #192/#193, which fixed ``session.py``'s own writer;
    this is the shared JSON writer. Three consequences, each deliberate:

    - A DANGLING link still writes where it points; linking a path is a
      request to write there.
    - The temp file is created beside the RESOLVED target, so the rename
      stays on one filesystem and remains atomic (beside the LINK it would
      hit EXDEV whenever the target lives on another mount).
    - The 0700 hardening stays on the directory cswap owns. Applying it to
      the resolved parent would narrow a directory belonging to something
      else, and raise ``PermissionError`` outright when that parent is not
      ours to chmod. The written file still gets 0600, and ``mkstemp``
      creates it 0600 to begin with, so the secret is never exposed.
    """
    target = Path(os.path.realpath(path)) if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        # `path.parent`, NOT the target's: see the docstring.
        os.chmod(path.parent, 0o700)
    fd, tmp_path = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        os.write(fd, json.dumps(data, indent=2).encode("utf-8"))
        os.close(fd)
        fd = -1
        replace_with_retry(tmp_path, str(target))
        if sys.platform != "win32":
            os.chmod(str(target), 0o600)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
