use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::settings;

pub const ACTION_KEYS: &[&str] = &[
    "MoveUp",
    "MoveDown",
    "MoveLeft",
    "MoveRight",
    "Sprint",
    "RT",
    "LT",
    "A",
    "B",
    "X",
    "Y",
    "LB",
    "RB",
    "LS",
    "RS",
    "Menu",
    "View",
    "DpadUp",
    "DpadDown",
    "DpadLeft",
    "DpadRight",
    "Headlights",
    "QuickThrow",
    "SwitchShoulder",
    "Dive",
    "VehicleAim",
    "Handbrake",
    "AircraftYawLeft",
    "AircraftYawRight",
    "Focus",
    "RightStickMouse",
    "LookUp",
    "LookDown",
    "LookLeft",
    "LookRight",
];

/// Newer native/vehicle/minigame action keys whose defaults are filled in when
/// loading an older `bindings.ini` that didn't mention them at all.
const BACKFILL_ACTIONS: &[&str] = &[
    "Headlights",
    "QuickThrow",
    "SwitchShoulder",
    "Dive",
    "VehicleAim",
    "Handbrake",
    "AircraftYawLeft",
    "AircraftYawRight",
    "Focus",
    "RightStickMouse",
];

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BindingsPayload {
    pub path: PathBuf,
    pub exists: bool,
    pub bindings: Bindings,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Bindings {
    /// The Keybinds tab has no master switch. Preserve the user's INI setting.
    pub enabled: bool,
    pub sensitivity: f32,
    pub native_aim: bool,
    pub aim_sensitivity: f32,
    pub invert_y: bool,
    pub menu_mouse: bool,
    pub prompts: String,
    pub keyboard_driving: bool,
    pub vehicle_auto_center: String,
    pub native_actions: bool,
    pub wheel_weapon_switch: bool,
    pub sprint_mode: String,
    pub keys: BTreeMap<String, Vec<String>>,
}

impl Default for Bindings {
    fn default() -> Self {
        let mut keys = BTreeMap::new();
        for &(action, list) in &[
            ("MoveUp", &["W"][..]),
            ("MoveDown", &["S"][..]),
            ("MoveLeft", &["A"][..]),
            ("MoveRight", &["D"][..]),
            // Default is empty because A = Shift, Enter maps Shift directly to
            // Run/Sprint on GTA VI's Classic scheme without crouching.
            ("Sprint", &[][..]),
            ("RT", &["Mouse1"][..]),
            ("LT", &["Mouse2"][..]),
            ("A", &["Shift", "Enter"][..]),
            ("B", &["R", "Backspace"][..]),
            ("X", &["Space", "X"][..]),
            ("Y", &["F"][..]),
            ("LB", &["Tab"][..]),
            ("RB", &["Q", "Mouse5"][..]),
            ("LS", &["Ctrl"][..]),
            ("RS", &["C", "Mouse3"][..]),
            ("Menu", &["Esc"][..]),
            ("View", &["V"][..]),
            ("DpadUp", &["Up"][..]),
            ("DpadDown", &["Down"][..]),
            ("DpadLeft", &["Left"][..]),
            ("DpadRight", &["E", "Right"][..]),
            ("Headlights", &["H"][..]),
            ("QuickThrow", &["G"][..]),
            ("SwitchShoulder", &["X"][..]),
            ("Dive", &["Ctrl"][..]),
            ("VehicleAim", &["Mouse2"][..]),
            ("Handbrake", &["Space"][..]),
            ("AircraftYawLeft", &["Q"][..]),
            ("AircraftYawRight", &["E"][..]),
            ("Focus", &["CapsLock", "Mouse4"][..]),
            ("RightStickMouse", &["Alt"][..]),
            ("LookUp", &["I"][..]),
            ("LookDown", &["K"][..]),
            ("LookLeft", &["J"][..]),
            ("LookRight", &["L"][..]),
        ] {
            keys.insert(
                action.to_owned(),
                list.iter().map(|s| (*s).to_owned()).collect(),
            );
        }
        Self {
            enabled: true,
            sensitivity: 0.135,
            native_aim: true,
            aim_sensitivity: 0.0015,
            invert_y: false,
            menu_mouse: true,
            prompts: "auto".to_owned(),
            keyboard_driving: true,
            vehicle_auto_center: "auto".to_owned(),
            native_actions: true,
            wheel_weapon_switch: true,
            sprint_mode: "tap".to_owned(),
            keys,
        }
    }
}

pub fn resolve_path(bindings: &Path, game_dir: &Path, base: &Path) -> PathBuf {
    if !bindings.as_os_str().is_empty() {
        return bindings.to_owned();
    }
    if !game_dir.as_os_str().is_empty() {
        return game_dir.join("bindings.ini");
    }
    base.join("bindings.ini")
}

fn parse_flag(input: &str) -> Option<bool> {
    match input.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn is_unbound(input: &str) -> bool {
    matches!(
        input.trim().to_ascii_lowercase().as_str(),
        "" | "none" | "unbound" | "off"
    )
}

fn normalize_sprint_mode(input: &str) -> Option<&'static str> {
    match input.trim().to_ascii_lowercase().as_str() {
        "click" => Some("click"),
        "hold" | "holdls" => Some("hold"),
        "tap" | "tapa" => Some("tap"),
        "holda" => Some("holda"),
        _ => None,
    }
}

fn normalize_prompts(input: &str) -> Option<&'static str> {
    match input.trim().to_ascii_lowercase().as_str() {
        "auto" => Some("auto"),
        "keys" | "keycaps" | "keyboard" | "kb" => Some("keys"),
        "xbox" => Some("xbox"),
        "playstation" | "ps" | "dualsense" => Some("playstation"),
        _ => None,
    }
}

fn normalize_auto_center(input: &str) -> Option<&'static str> {
    match input.trim().to_ascii_lowercase().as_str() {
        "auto" | "delay" | "pc" => Some("auto"),
        "0" | "off" | "false" | "no" | "never" => Some("off"),
        "1" | "on" | "true" | "yes" | "stock" => Some("on"),
        _ => None,
    }
}

pub fn normalize_key(token: &str) -> Result<String> {
    let trimmed = token.trim();
    ensure!(!trimmed.is_empty(), "Key binding cannot be empty");
    let upper = trimmed.to_ascii_uppercase();
    if upper.len() == 1 && upper.as_bytes()[0].is_ascii_alphanumeric() {
        return Ok(upper);
    }
    if let Some(hex) = upper.strip_prefix("0X") {
        let code = u8::from_str_radix(hex, 16)
            .with_context(|| format!("Invalid hex virtual key code: {trimmed}"))?;
        ensure!(
            code > 0 && code < 255,
            "Virtual key code must be between 0x01 and 0xFE: {trimmed}"
        );
        return Ok(format!("0x{code:02X}"));
    }
    if let Some(rest) = upper.strip_prefix('F')
        && let Ok(n) = rest.parse::<u8>()
        && (1..=12).contains(&n)
    {
        return Ok(format!("F{n}"));
    }
    if let Some(rest) = upper.strip_prefix("NUMPAD").or_else(|| upper.strip_prefix("NUM"))
        && rest.len() == 1
        && rest.as_bytes()[0].is_ascii_digit()
    {
        return Ok(format!("Num{rest}"));
    }
    // The game's punctuation names (it writes them when a key is rebound in
    // game, F10): kept as virtual key codes, as the Controls tab records them.
    if let Some(code) = punctuation_vk(&upper) {
        return Ok(format!("0x{code:02X}"));
    }
    // Every name the game reads (crates/larp-hle gameinput/mnk.rs `key`).
    let named = match upper.as_str() {
        "MOUSE1" | "LMB" | "LEFTMOUSE" => "Mouse1",
        "MOUSE2" | "RMB" | "RIGHTMOUSE" => "Mouse2",
        "MOUSE3" | "MMB" => "Mouse3",
        "MOUSE4" | "MB4" | "XBUTTON1" => "Mouse4",
        "MOUSE5" | "MB5" | "XBUTTON2" => "Mouse5",
        "WHEELUP" => "WheelUp",
        "WHEELDOWN" => "WheelDown",
        "BACKSPACE" | "BKSP" | "BACK" => "Backspace",
        "TAB" => "Tab",
        "ENTER" | "RETURN" => "Enter",
        "SHIFT" => "Shift",
        "LSHIFT" | "LEFT_SHIFT" | "LEFTSHIFT" => "LShift",
        "RSHIFT" | "RIGHT_SHIFT" | "RIGHTSHIFT" => "RShift",
        "CTRL" | "CONTROL" => "Ctrl",
        "LCTRL" | "LCONTROL" | "LEFT_CTRL" | "LEFTCTRL" => "LCtrl",
        "RCTRL" | "RCONTROL" | "RIGHT_CTRL" | "RIGHTCTRL" => "RCtrl",
        "ALT" | "MENU" => "Alt",
        "LALT" | "LMENU" | "LEFT_ALT" | "LEFTALT" => "LAlt",
        "RALT" | "RMENU" | "RIGHT_ALT" | "RIGHTALT" => "RAlt",
        "CAPSLOCK" | "CAPS" => "CapsLock",
        "ESC" | "ESCAPE" => "Esc",
        "SPACE" | "SPACEBAR" => "Space",
        "PAGEUP" | "PGUP" => "PageUp",
        "PAGEDOWN" | "PGDN" => "PageDown",
        "END" => "End",
        "HOME" => "Home",
        "INSERT" | "INS" => "Insert",
        "DELETE" | "DEL" => "Delete",
        "LEFT" | "ARROW_LEFT" => "Left",
        "UP" | "ARROW_UP" => "Up",
        "RIGHT" | "ARROW_RIGHT" => "Right",
        "DOWN" | "ARROW_DOWN" => "Down",
        _ => bail!("Unsupported key binding: {trimmed}"),
    };
    Ok(named.to_owned())
}

/// The virtual key code of a punctuation key by the game's name for it.
fn punctuation_vk(upper: &str) -> Option<u8> {
    Some(match upper {
        "SEMICOLON" => 0xBA,
        "EQUALS" | "PLUS" => 0xBB,
        "COMMA" => 0xBC,
        "MINUS" => 0xBD,
        "PERIOD" | "DOT" => 0xBE,
        "SLASH" => 0xBF,
        "GRAVE" | "TILDE" => 0xC0,
        "LBRACKET" => 0xDB,
        "BACKSLASH" => 0xDC,
        "RBRACKET" => 0xDD,
        "QUOTE" | "APOSTROPHE" => 0xDE,
        _ => return None,
    })
}

/// Older action names the game still reads.
const ACTION_ALIASES: &[(&str, &str)] = &[
    ("quick_throw", "QuickThrow"),
    ("switch_shoulder", "SwitchShoulder"),
    ("vehicle_aim", "VehicleAim"),
    ("aircraft_yaw_left", "AircraftYawLeft"),
    ("YawLeft", "AircraftYawLeft"),
    ("aircraft_yaw_right", "AircraftYawRight"),
    ("YawRight", "AircraftYawRight"),
    ("right_stick_mouse", "RightStickMouse"),
];

fn canonical_action(name: &str) -> Option<&'static str> {
    ACTION_KEYS
        .iter()
        .copied()
        .find(|candidate| candidate.eq_ignore_ascii_case(name))
        .or_else(|| {
            ACTION_ALIASES
                .iter()
                .find(|(alias, _)| alias.eq_ignore_ascii_case(name))
                .map(|&(_, action)| action)
        })
}

pub fn parse(text: &str) -> Result<Bindings> {
    parse_with_extras(text, |_| {})
}

fn parse_with_extras(text: &str, mut keep: impl FnMut(&str)) -> Result<Bindings> {
    let defaults = Bindings::default();
    let mut b = Bindings {
        enabled: defaults.enabled,
        sensitivity: 0.135,
        native_aim: true,
        aim_sensitivity: 0.0015,
        invert_y: false,
        menu_mouse: true,
        prompts: defaults.prompts.clone(),
        keyboard_driving: defaults.keyboard_driving,
        vehicle_auto_center: defaults.vehicle_auto_center.clone(),
        native_actions: defaults.native_actions,
        wheel_weapon_switch: defaults.wheel_weapon_switch,
        sprint_mode: "click".to_owned(),
        keys: ACTION_KEYS
            .iter()
            .map(|&k| (k.to_owned(), Vec::new()))
            .collect(),
    };
    let mut seen_actions = std::collections::HashSet::<&'static str>::new();
    for (idx, raw_line) in text.trim_start_matches('\u{FEFF}').lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            keep(raw_line);
            continue;
        }
        let line_no = idx + 1;
        let Some((lhs, rhs)) = line.split_once('=') else {
            bail!("bindings.ini line {line_no}: expected Key = Value");
        };
        let key = lhs.trim();
        let val = rhs.trim();
        if key.eq_ignore_ascii_case("Enabled") {
            b.enabled = parse_flag(val)
                .with_context(|| format!("bindings.ini line {line_no}: invalid Enabled"))?;
            continue;
        }
        if key.eq_ignore_ascii_case("Sensitivity") {
            let parsed: f32 = val
                .parse()
                .ok()
                .filter(|v: &f32| v.is_finite() && *v > 0.0)
                .with_context(|| format!("bindings.ini line {line_no}: invalid Sensitivity"))?;
            b.sensitivity = parsed;
            continue;
        }
        if key.eq_ignore_ascii_case("AimSensitivity") || key.eq_ignore_ascii_case("MouseSensitivity") {
            let parsed: f32 = val
                .parse()
                .ok()
                .filter(|v: &f32| v.is_finite() && *v > 0.0)
                .with_context(|| format!("bindings.ini line {line_no}: invalid AimSensitivity"))?;
            b.aim_sensitivity = parsed;
            continue;
        }
        if key.eq_ignore_ascii_case("NativeAim") {
            b.native_aim = parse_flag(val)
                .with_context(|| format!("bindings.ini line {line_no}: invalid NativeAim"))?;
            continue;
        }
        if key.eq_ignore_ascii_case("InvertY") {
            b.invert_y = parse_flag(val)
                .with_context(|| format!("bindings.ini line {line_no}: invalid InvertY"))?;
            continue;
        }
        if key.eq_ignore_ascii_case("MenuMouse") {
            b.menu_mouse = parse_flag(val)
                .with_context(|| format!("bindings.ini line {line_no}: invalid MenuMouse"))?;
            continue;
        }
        if key.eq_ignore_ascii_case("Prompts") {
            b.prompts = normalize_prompts(val)
                .with_context(|| format!("bindings.ini line {line_no}: invalid Prompts"))?
                .to_owned();
            continue;
        }
        if key.eq_ignore_ascii_case("KeyboardDriving") || key.eq_ignore_ascii_case("keyboard_driving") {
            b.keyboard_driving = parse_flag(val)
                .with_context(|| format!("bindings.ini line {line_no}: invalid KeyboardDriving"))?;
            continue;
        }
        if key.eq_ignore_ascii_case("VehicleAutoCenter") || key.eq_ignore_ascii_case("vehicle_auto_center") {
            b.vehicle_auto_center = normalize_auto_center(val)
                .with_context(|| format!("bindings.ini line {line_no}: invalid VehicleAutoCenter"))?
                .to_owned();
            continue;
        }
        if key.eq_ignore_ascii_case("NativeActions") || key.eq_ignore_ascii_case("native_actions") {
            b.native_actions = parse_flag(val)
                .with_context(|| format!("bindings.ini line {line_no}: invalid NativeActions"))?;
            continue;
        }
        if key.eq_ignore_ascii_case("WheelWeaponSwitch") || key.eq_ignore_ascii_case("wheel_weapon_switch") {
            b.wheel_weapon_switch = parse_flag(val)
                .with_context(|| format!("bindings.ini line {line_no}: invalid WheelWeaponSwitch"))?;
            continue;
        }
        if key.eq_ignore_ascii_case("SprintMode") {
            b.sprint_mode = normalize_sprint_mode(val)
                .with_context(|| format!("bindings.ini line {line_no}: invalid SprintMode"))?
                .to_owned();
            continue;
        }
        // The game skips unknown settings. Keep them for newer versions and mods.
        let Some(action) = canonical_action(key) else {
            keep(raw_line);
            continue;
        };
        seen_actions.insert(action);
        let entry = b.keys.entry(action.to_owned()).or_default();
        // The game uses the last assignment for single-key actions. Combining
        // an alias with its replacement would produce an unreadable key list.
        if BACKFILL_ACTIONS.contains(&action) && action != "Focus" {
            entry.clear();
        }
        if is_unbound(val) {
            entry.clear();
            continue;
        }
        for part in val.split(',') {
            if is_unbound(part) {
                continue;
            }
            let norm = normalize_key(part)
                .with_context(|| format!("bindings.ini line {line_no}: invalid key"))?;
            if !entry.iter().any(|k| k.eq_ignore_ascii_case(&norm)) {
                entry.push(norm);
            }
        }
    }
    // Backfill newly added native/vehicle/minigame action defaults when reading
    // an older bindings.ini that never specified them.
    for &action in BACKFILL_ACTIONS {
        if !seen_actions.contains(action)
            && let Some(def_keys) = defaults.keys.get(action)
        {
            b.keys.insert(action.to_owned(), def_keys.clone());
        }
    }
    Ok(b)
}

pub fn validate_and_normalize(mut b: Bindings) -> Result<Bindings> {
    ensure!(
        b.sensitivity.is_finite() && b.sensitivity > 0.0 && b.sensitivity <= 5.0,
        "Stick sensitivity must be between 0.005 and 5.0"
    );
    ensure!(
        b.aim_sensitivity.is_finite() && (0.00005..=0.05).contains(&b.aim_sensitivity),
        "1:1 Aim sensitivity must be between 0.00005 and 0.05"
    );
    b.sprint_mode = normalize_sprint_mode(&b.sprint_mode)
        .context("Sprint mode must be click, hold, tap, or holda")?
        .to_owned();
    b.prompts = normalize_prompts(&b.prompts)
        .context("Prompts must be auto, keys, xbox, or playstation")?
        .to_owned();
    b.vehicle_auto_center = normalize_auto_center(&b.vehicle_auto_center)
        .context("Vehicle auto-center must be auto, off, or on")?
        .to_owned();

    let mut normalized_keys: BTreeMap<String, Vec<String>> = ACTION_KEYS
        .iter()
        .map(|&k| (k.to_owned(), Vec::new()))
        .collect();
    for (action, list) in b.keys {
        let Some(canon) = canonical_action(&action) else {
            bail!("Unknown keybind action '{action}'");
        };
        let mut out = Vec::new();
        for token in list {
            if is_unbound(&token) {
                continue;
            }
            let norm = normalize_key(&token)?;
            if !out
                .iter()
                .any(|existing: &String| existing.eq_ignore_ascii_case(&norm))
            {
                out.push(norm);
            }
        }
        normalized_keys.insert(canon.to_owned(), out);
    }
    b.keys = normalized_keys;
    Ok(b)
}

pub fn format_ini(b: &Bindings) -> String {
    let mut out = String::new();
    out.push_str("# Edit while the game is closed, or live via F10 -> Controls.\n");
    out.push_str("# Multiple keys for one button are separated by commas. Mouse1 = left, Mouse2 = right.\n");
    out.push_str("# A-Z, 0-9, named keys (CapsLock, Shift, Ctrl, Alt, Mouse1..5, WheelUp/WheelDown, F1..F12,\n");
    out.push_str("# Num0..Num9, Arrows), or Windows virtual key codes such as 0xA2.\n");
    out.push_str("# Live hotkeys: F5 = on-foot mode, F6 = cursor lock, F7 = first-person, F8 = auto-center, [/] = AimSensitivity\n");
    out.push_str("# Enabled = 0 disables VODKA's mouse and keyboard input.\n");
    out.push_str(&format!("Enabled = {}\n", u8::from(b.enabled)));
    out.push_str(&format!("Sensitivity = {}\n", b.sensitivity));
    out.push_str(&format!("NativeAim = {}\n", u8::from(b.native_aim)));
    out.push_str(&format!("AimSensitivity = {}\n", b.aim_sensitivity));
    out.push_str(&format!("InvertY = {}\n", u8::from(b.invert_y)));
    out.push_str(&format!("MenuMouse = {}\n", u8::from(b.menu_mouse)));
    out.push_str(&format!("Prompts = {}\n", b.prompts));
    out.push_str(&format!("KeyboardDriving = {}\n", u8::from(b.keyboard_driving)));
    out.push_str(&format!("VehicleAutoCenter = {}\n", b.vehicle_auto_center));
    out.push_str(&format!("NativeActions = {}\n", u8::from(b.native_actions)));
    out.push_str(&format!("WheelWeaponSwitch = {}\n", u8::from(b.wheel_weapon_switch)));

    let write_action = |out: &mut String, action: &str, write_none: bool| {
        if let Some(list) = b.keys.get(action)
            && !list.is_empty()
        {
            out.push_str(&format!("{action} = {}\n", list.join(", ")));
        } else if write_none {
            out.push_str(&format!("{action} = none\n"));
        }
    };

    for action in [
        "Headlights",
        "QuickThrow",
        "SwitchShoulder",
        "Dive",
        "VehicleAim",
        "Handbrake",
        "AircraftYawLeft",
        "AircraftYawRight",
        "Focus",
        "RightStickMouse",
    ] {
        write_action(&mut out, action, true);
    }

    for action in ["MoveUp", "MoveDown", "MoveLeft", "MoveRight"] {
        write_action(&mut out, action, false);
    }
    write_action(&mut out, "Sprint", true);
    out.push_str(&format!("SprintMode = {}\n", b.sprint_mode));
    for action in [
        "RT",
        "LT",
        "A",
        "B",
        "X",
        "Y",
        "LB",
        "RB",
        "LS",
        "RS",
        "Menu",
        "View",
        "DpadUp",
        "DpadDown",
        "DpadLeft",
        "DpadRight",
        "LookUp",
        "LookDown",
        "LookLeft",
        "LookRight",
    ] {
        write_action(&mut out, action, false);
    }
    out
}

pub fn load(path: &Path) -> Result<BindingsPayload> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(BindingsPayload {
            path: path.to_owned(),
            exists: true,
            bindings: parse(&text)?,
        }),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(BindingsPayload {
            path: path.to_owned(),
            exists: false,
            bindings: Bindings::default(),
        }),
        Err(error) => Err(error).with_context(|| format!("Reading {}", path.display())),
    }
}

pub fn save(path: &Path, bindings: Bindings) -> Result<BindingsPayload> {
    let mut clean = validate_and_normalize(bindings)?;
    // Preserve sections and unknown assignments from disk without exposing
    // arbitrary INI lines as writable fields in the frontend payload.
    let mut extras = String::new();
    let original = settings::read_optional(path)?;
    if !original.is_empty() {
        let on_disk = parse_with_extras(&original, |line| {
            extras.push_str(line);
            extras.push('\n');
        })?;
        // The user may have edited the switch while the Keybinds tab was open.
        clean.enabled = on_disk.enabled;
    }
    write_bindings(path, clean, &extras)
}

fn write_bindings(path: &Path, clean: Bindings, extras: &str) -> Result<BindingsPayload> {
    let mut ini = format_ini(&clean);
    ini.push_str(extras);
    settings::atomic_write(path, ini.as_bytes())?;
    Ok(BindingsPayload {
        path: path.to_owned(),
        exists: true,
        bindings: clean,
    })
}

/// Lenient read of the `Enabled` switch (last valid line wins, like `parse`),
/// so a reset keeps it even when the rest of the file no longer parses.
fn scan_enabled(text: &str) -> Option<bool> {
    text.trim_start_matches('\u{FEFF}').lines().rev().find_map(|raw| {
        let (key, val) = raw.split('#').next().unwrap_or("").split_once('=')?;
        if key.trim().eq_ignore_ascii_case("Enabled") {
            parse_flag(val)
        } else {
            None
        }
    })
}

/// Restores the default keybinds but keeps the on-disk `Enabled` switch: the
/// Keybinds tab neither shows nor owns it, so a reset must not silently turn
/// VODKA's mouse and keyboard back on for TrueKeys / input-mod users.
pub fn reset(path: &Path) -> Result<BindingsPayload> {
    let mut defaults = Bindings::default();
    if let Some(enabled) = scan_enabled(&settings::read_optional(path)?) {
        defaults.enabled = enabled;
    }
    write_bindings(path, defaults, "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_bindings_roundtrip_and_preserve_rockstar_pc_defaults() {
        let def = Bindings::default();
        let text = format_ini(&def);
        assert!(text.contains("Prompts = auto"));
        assert!(text.contains("KeyboardDriving = 1"));
        assert!(text.contains("VehicleAutoCenter = auto"));
        assert!(text.contains("NativeActions = 1"));
        assert!(text.contains("WheelWeaponSwitch = 1"));
        assert!(text.contains("Sprint = none"));
        assert!(text.contains("A = Shift, Enter"));
        assert!(text.contains("Enabled = 1"));
        let parsed = parse(&text).expect("default ini should parse cleanly");
        assert_eq!(parsed, def);
    }

    #[test]
    fn enabled_off_survives_load_save_and_reset() {
        // TrueKeys / input-mod users turn VODKA's mouse and keyboard off by
        // hand; saving from the Keybinds tab must not turn it back on.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bindings.ini");
        fs::write(&path, "\u{FEFF}Enabled = 0\nSensitivity = 0.2\nA = Enter\n").unwrap();

        let loaded = load(&path).unwrap();
        assert!(!loaded.bindings.enabled);

        // Simulate a Keybinds tab edit (the frontend sends the loaded object back).
        let payload = serde_json::to_value(&loaded.bindings).unwrap();
        assert_eq!(payload["enabled"], serde_json::Value::Bool(false));
        let mut edited: Bindings = serde_json::from_value(payload).unwrap();
        edited.keys.insert("B".to_owned(), vec!["R".to_owned()]);
        let saved = save(&path, edited).unwrap();
        assert!(!saved.bindings.enabled);
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("\nEnabled = 0\n"), "{text}");
        let reloaded = load(&path).unwrap().bindings;
        assert!(!reloaded.enabled);
        assert_eq!(reloaded.keys["A"], vec!["Enter"]);
        assert_eq!(reloaded.keys["B"], vec!["R"]);

        // Reset restores default keys but keeps the switch, even when the rest
        // of the file is broken.
        fs::write(&path, "\u{FEFF}Enabled = off\nA = NotAKey\n").unwrap();
        assert!(load(&path).is_err());
        let reset_payload = reset(&path).unwrap();
        assert!(!reset_payload.bindings.enabled);
        assert_eq!(reset_payload.bindings.keys, Bindings::default().keys);
        assert!(!load(&path).unwrap().bindings.enabled);

        // No file / no Enabled line keeps the default (on).
        let fresh = dir.path().join("fresh.ini");
        assert!(reset(&fresh).unwrap().bindings.enabled);
        assert!(parse("A = Enter\n").unwrap().enabled);
        assert!(parse("Enabled = maybe\n").is_err());
        // The lenient scan follows parse's last-line-wins and skips comments.
        assert_eq!(scan_enabled("Enabled = 0\n# Enabled = 1\n"), Some(false));
        assert_eq!(scan_enabled("Enabled = 0\nenabled = on # x\n"), Some(true));
        assert_eq!(scan_enabled("Enabled = maybe\n"), None);
    }

    #[test]
    fn legacy_bindings_backfill_native_actions_without_clobbering_custom_keys() {
        let legacy = "Sensitivity = 0.12\nMoveUp = W\nA = Enter\nSprint = Shift\nSprintMode = click\n";
        let parsed = parse(legacy).expect("legacy ini should parse");
        assert_eq!(parsed.keys["A"], vec!["Enter"]);
        assert_eq!(parsed.keys["Sprint"], vec!["Shift"]);
        assert_eq!(parsed.sprint_mode, "click");
        assert!(parsed.native_actions);
        assert!(parsed.keyboard_driving);
        assert_eq!(parsed.keys["Headlights"], vec!["H"]);
        assert_eq!(parsed.keys["Focus"], vec!["CapsLock", "Mouse4"]);
    }

    #[test]
    fn normalizes_named_alpha_and_hex_keys() {
        assert_eq!(normalize_key("w").unwrap(), "W");
        assert_eq!(normalize_key("mouse1").unwrap(), "Mouse1");
        assert_eq!(normalize_key("wheelup").unwrap(), "WheelUp");
        assert_eq!(normalize_key("capslock").unwrap(), "CapsLock");
        assert_eq!(normalize_key("f8").unwrap(), "F8");
        assert_eq!(normalize_key("numpad4").unwrap(), "Num4");
        assert_eq!(normalize_key("0xa2").unwrap(), "0xA2");
        assert!(normalize_key("0x00").is_err());
        assert!(normalize_key("0xFF").is_err());
        assert!(normalize_key("NotAKey").is_err());
    }

    #[test]
    fn editing_bindings_preserves_unknown_assignments_with_their_sections() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bindings.ini");
        fs::write(&path, "[Controls]\nA = Comma\n").unwrap();
        let mut edited = load(&path).unwrap().bindings;
        edited.keys.insert("A".to_owned(), vec!["Enter".to_owned()]);
        let updated = "[Controls]\nEnabled = 0\nA = Comma\n[Plugin]\nCustom = 42 # keep\n";
        fs::write(&path, updated).unwrap();
        for _ in 0..2 {
            edited = save(&path, edited).unwrap().bindings;
            assert!(!edited.enabled);
        }
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.ends_with("[Controls]\n[Plugin]\nCustom = 42 # keep\n"));
        assert_eq!(text.matches("Custom =").count(), 1);
        assert_eq!(load(&path).unwrap().bindings.keys["A"], vec!["Enter"]);
    }

    #[test]
    fn legacy_aliases_preserve_overrides_and_unbound_actions() {
        let legacy = "keyboard_driving = off\nvehicle_auto_center = never\n\
                      native_actions = no\nwheel_weapon_switch = 0\n\
                      YawLeft = Q\nAircraftYawLeft = Z\nright_stick_mouse = none\n\
                      Focus = CapsLock\nFocus = Mouse4\n";
        let parsed = parse(legacy).unwrap();
        assert!(!parsed.keyboard_driving);
        assert_eq!(parsed.vehicle_auto_center, "off");
        assert!(!parsed.native_actions);
        assert!(!parsed.wheel_weapon_switch);
        assert_eq!(parsed.keys["AircraftYawLeft"], vec!["Z"]);
        assert!(parsed.keys["RightStickMouse"].is_empty());
        assert_eq!(parsed.keys["Focus"], vec!["CapsLock", "Mouse4"]);
        assert_eq!(parse(&format_ini(&parsed)).unwrap(), parsed);
    }

    #[test]
    fn reads_what_the_game_writes() {
        // Named keys and punctuation emitted by the in-game F10 menu.
        for name in [
            "Mouse1", "Mouse5", "WheelUp", "Backspace", "LShift", "RCtrl", "LAlt", "CapsLock", "Esc",
            "PageUp", "Insert", "Num0", "F12", "Semicolon", "Equals", "Comma", "Minus", "Period",
            "Slash", "Grave", "LBracket", "Backslash", "RBracket", "Quote", "0x7C",
        ] {
            assert!(normalize_key(name).is_ok(), "{name}");
        }
        assert_eq!(normalize_key("Comma").unwrap(), "0xBC");
        assert_eq!(normalize_key("tilde").unwrap(), "0xC0");
        assert_eq!(normalize_key("LBracket").unwrap(), "0xDB");
        assert_eq!(normalize_key("Quote").unwrap(), "0xDE");
        assert_eq!(normalize_key("LeftMouse").unwrap(), "Mouse1");
        assert_eq!(normalize_key("Spacebar").unwrap(), "Space");
        assert_eq!(normalize_key("LControl").unwrap(), "LCtrl");
        assert_eq!(normalize_key("arrow_up").unwrap(), "Up");

        // An older file: a section header, an unknown key and old names, as the game reads it.
        let legacy = "[Controls]\nMouseSensitivity = 0.002\nUnknownLegacyKey = 123\n\
                      YawLeft = Z\nquick_throw = Grave\nA = Shift, Comma\nLookUp = I\n";
        let parsed = parse(legacy).expect("legacy ini should parse");
        assert_eq!(parsed.aim_sensitivity, 0.002);
        assert_eq!(parsed.keys["AircraftYawLeft"], vec!["Z"]);
        assert_eq!(parsed.keys["QuickThrow"], vec!["0xC0"]);
        assert_eq!(parsed.keys["A"], vec!["Shift", "0xBC"]);
        assert_eq!(parsed.keys["LookUp"], vec!["I"]);
        assert_eq!(parse(&format_ini(&parsed)).unwrap(), parsed);
        assert!(parse("A = NotAKey\n").is_err());
        assert!(parse("just text\n").is_err());
    }
}
