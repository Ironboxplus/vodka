//! The title's mip job limits, kept in step with the frame rate.
//!
//! The title fills a mip job once a frame and refuses a texture's request
//! for the job once the job holds its limit of fresh loads or of entries
//! (`tex_mip_request_eligible_q`, `larp_game::hooks::MipCounts`): limits a
//! frame, sized for the frame rate the title runs at on the console. At a
//! lower frame rate the same limits pass fewer requests a second while the
//! view moves as fast, and textures are asked for later than the title
//! meant. Measured on a 6C/12T host at 21 frames a second with the title's
//! interval at 60, driving through the city: of 190 to 550 requests looked
//! at a frame, 190 refused by the fresh-load limit and 45 by the entry
//! limit; with both limits three times the title's own, 40 and 9, and
//! textures loaded 350 a second against 450 (560 with the title's lowering
//! of bands at speed off as well).
//!
//! So the two limits are the title's own times the frames it misses: the
//! frame step it measures over the interval it runs at, in steps of a
//! quarter, never under its own and at most [`MOST`] percent of them
//! (`LARP_TEX_JOB_LIMITS`: `off` leaves the title's, a number is a fixed
//! percentage). The page limit, the third, is left: it bounds what a job's
//! entries take.
//!
//! The title also lowers the band of a texture that is coming closer while
//! it moves faster than a speed of its own
//! (`tex_stream_band_motion_demote_q` over `g_tex_stream_speed_threshold_q`,
//! 28 as the title sets it). `LARP_TEX_SPEED_DEMOTE=off` puts that speed out
//! of reach.
//!
//! The limits and the speed are plain numbers in the title's image that it
//! writes when it starts and reads from then on. They are written here once
//! a frame, from what the title itself last put there: a value of its own
//! that differs from what was written is taken as its new one.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// Where the title keeps them (absolute addresses): the three job limits
/// (u32, 4 apart), `g_frame_step_ms_q` (u32) and
/// `g_tex_stream_speed_threshold_q` (f32).
#[derive(Clone, Copy, Debug)]
pub struct Title {
    pub limits: usize,
    pub step: usize,
    pub speed_threshold: usize,
}

static AT: OnceLock<Title> = OnceLock::new();

/// The most the limits are raised to, in percent of the title's own.
const MOST: u32 = 400;
/// The limits move in steps of this many percent.
const STEP: u32 = 25;
/// A speed nothing reaches.
const NEVER: f32 = 1.0e9;

/// What `LARP_TEX_JOB_LIMITS` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asked {
    /// The title's own limits.
    Off,
    /// The title's own times the frames it misses.
    Auto,
    /// This percentage of the title's own.
    Percent(u32),
}

fn asked_for(text: Option<&str>) -> Asked {
    match text.map(str::trim) {
        None | Some("" | "auto" | "AUTO") => Asked::Auto,
        Some("0" | "off" | "OFF" | "100") => Asked::Off,
        Some(number) => number
            .parse::<u32>()
            .map_or(Asked::Auto, |p| Asked::Percent(p.clamp(100, MOST))),
    }
}

fn asked() -> Asked {
    static ASKED: OnceLock<Asked> = OnceLock::new();
    *ASKED.get_or_init(|| asked_for(std::env::var("LARP_TEX_JOB_LIMITS").ok().as_deref()))
}

/// Whether the title's lowering of rising bands at speed is kept off
/// (`LARP_TEX_SPEED_DEMOTE=off`).
fn demote_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        matches!(
            std::env::var("LARP_TEX_SPEED_DEMOTE")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "off" | "OFF")
        )
    })
}

/// The percentage of its own limits that gives a job as many requests a
/// second at a frame step of `step_ms` as the title's own give at an
/// interval of `interval_us`: the frames missed, in steps of [`STEP`],
/// never under 100 and at most [`MOST`]. 100 while either is unknown.
fn percent_for(interval_us: u64, step_ms: u32) -> u32 {
    if interval_us == 0 || step_ms == 0 {
        return 100;
    }
    let percent = u64::from(step_ms) * 100_000 / interval_us;
    (percent as u32 / STEP * STEP).clamp(100, MOST)
}

/// The percentage held, moved to `wanted` only once that is a whole
/// [`STEP`] away: a frame step that wavers around a boundary leaves the
/// limits where they are.
fn settled(held: u32, wanted: u32) -> u32 {
    if held.abs_diff(wanted) >= STEP {
        wanted
    } else {
        held
    }
}

/// `own` at `percent` of itself.
fn scaled(own: u32, percent: u32) -> u32 {
    (u64::from(own) * u64::from(percent) / 100).min(u64::from(u32::MAX - 1)) as u32
}

/// The title's own value, from what it holds now and what was last written
/// over it: what it holds, unless that is what was written.
fn own_of(now: u32, wrote: u32, own: u32) -> u32 {
    if now == wrote { own } else { now }
}

/// The frame step, smoothed over about sixteen frames, in 1/16 ms.
static SMOOTHED: AtomicU32 = AtomicU32::new(0);
/// The percentage the limits are held at.
static PERCENT: AtomicU32 = AtomicU32::new(100);
/// The title's own two limits and speed threshold (f32 bits), and what was
/// last written over each (`u32::MAX`: nothing yet).
static OWN: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
static WROTE: [AtomicU32; 3] = [const { AtomicU32::new(u32::MAX) }; 3];

/// The title's limits and speed are at `at`. Call before the title runs.
pub fn install(at: Title) {
    if AT.set(at).is_ok() {
        tracing::info!(
            limits = ?asked(),
            speed_demote = if demote_off() { "off" } else { "the title's" },
            "texture streaming: the mip job limits follow the frame rate (LARP_TEX_JOB_LIMITS=off leaves the title's; \
             LARP_TEX_SPEED_DEMOTE=off keeps full bands at speed)"
        );
    }
}

/// One value of the title's, written as wanted from its own.
///
/// # Safety
/// `address` is a live u32 (or f32) of the title's.
unsafe fn hold(i: usize, address: usize, wanted: impl FnOnce(u32) -> u32) {
    // SAFETY: by the contract.
    let now = unsafe { std::ptr::read_volatile(address as *const u32) };
    let wrote = WROTE[i].load(Relaxed);
    let own = own_of(now, wrote, OWN[i].load(Relaxed));
    OWN[i].store(own, Relaxed);
    let want = wanted(own);
    if want != now {
        // SAFETY: by the contract.
        unsafe { std::ptr::write_volatile(address as *mut u32, want) };
    }
    WROTE[i].store(want, Relaxed);
}

/// Once a frame: the limits and the speed threshold as they should stand.
pub(crate) fn frame() {
    let Some(at) = AT.get() else { return };
    // SAFETY: the title's frame step, a u32 in its image.
    let step = unsafe { std::ptr::read_volatile(at.step as *const u32) };
    if step != 0 {
        // Sixteenths of a millisecond; the first frame takes the step whole.
        let before = SMOOTHED.load(Relaxed);
        let now = step.min(1000) * 16;
        SMOOTHED.store(
            if before == 0 {
                now
            } else {
                before - before / 16 + now / 16
            },
            Relaxed,
        );
    }
    let percent = match asked() {
        Asked::Off => 100,
        Asked::Percent(p) => p,
        Asked::Auto => settled(
            PERCENT.load(Relaxed),
            percent_for(crate::frame::interval_us(), SMOOTHED.load(Relaxed) / 16),
        ),
    };
    let before = PERCENT.swap(percent, Relaxed);
    let off = demote_off();
    // SAFETY: the title's two limits and its speed threshold, plain numbers
    // its streaming reads.
    unsafe {
        for i in 0..2 {
            hold(i, at.limits + 4 * i, |own| scaled(own, percent));
        }
        // A threshold of 0 is one the title has not set yet.
        hold(2, at.speed_threshold, |own| {
            if off && own != 0 {
                NEVER.to_bits()
            } else {
                own
            }
        });
    }
    say(before, percent);
}

/// The frame of the last line about the limits (`u64::MAX`: none yet).
static SAID_AT: AtomicU64 = AtomicU64::new(u64::MAX);
/// Frames between two lines about a change of the percentage, at least.
const SAY_EVERY: u64 = 600;

/// Whether a line is due at `frame`, the last one said at `said`
/// (`u64::MAX`: none yet): the first once the title's own limits are
/// `known`, then a percentage that `changed`, [`SAY_EVERY`] frames apart.
fn worth_saying(said: u64, frame: u64, changed: bool, known: bool) -> bool {
    if said == u64::MAX {
        return known;
    }
    changed && frame.saturating_sub(said) >= SAY_EVERY
}

/// A line when the percentage the limits are held at changed from
/// `before`, at most one every [`SAY_EVERY`] frames, and the first once the
/// title's own limits are known: what was read and written can be told
/// from a log.
fn say(before: u32, percent: u32) {
    let own = [OWN[0].load(Relaxed), OWN[1].load(Relaxed)];
    let frame = crate::frame::current();
    if !worth_saying(
        SAID_AT.load(Relaxed),
        frame,
        before != percent,
        own != [0, 0],
    ) {
        return;
    }
    SAID_AT.store(frame, Relaxed);
    tracing::info!(
        percent,
        own = ?own,
        held = ?[scaled(own[0], percent), scaled(own[1], percent)],
        step_ms = SMOOTHED.load(Relaxed) / 16,
        interval_us = crate::frame::interval_us(),
        "texture streaming: mip job limits (fresh loads, entries) at the title's own times the frames it misses"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At the frame rate the title runs at on the console its limits stand;
    /// at a lower one a job passes as many requests a second as there.
    #[test]
    fn the_limits_make_up_for_the_frames_the_title_misses() {
        const SIXTY: u64 = 16_667;
        const THIRTY: u64 = 33_333;
        // On time, and faster than asked: the title's own.
        assert_eq!(percent_for(SIXTY, 16), 100);
        assert_eq!(percent_for(SIXTY, 17), 100);
        assert_eq!(percent_for(SIXTY, 8), 100);
        // The steps measured driving through the city on a 6C/12T host (40 to 52 ms at an interval of 60).
        assert_eq!(percent_for(SIXTY, 40), 225);
        assert_eq!(percent_for(SIXTY, 47), 275);
        assert_eq!(percent_for(SIXTY, 52), 300);
        // Never past the most, however long a frame (a load, a pause).
        assert_eq!(percent_for(SIXTY, 100), MOST);
        assert_eq!(percent_for(SIXTY, 5000), MOST);
        // The same frames against an interval of 30 miss far fewer.
        assert_eq!(percent_for(THIRTY, 40), 100);
        assert_eq!(percent_for(THIRTY, 47), 125);
        // Nothing known yet.
        assert_eq!(percent_for(0, 47), 100);
        assert_eq!(percent_for(SIXTY, 0), 100);
        // Requests a second are what the title's own limit gives at its interval, within a step.
        for step in 17..=66u32 {
            let percent = percent_for(SIXTY, step);
            let a_second = f64::from(scaled(128, percent)) * 1000.0 / f64::from(step);
            let meant = 128.0 * 1_000_000.0 / SIXTY as f64;
            assert!(
                a_second <= meant * 1.001 && a_second >= meant * 0.78,
                "step {step}: {a_second} of {meant}"
            );
        }
    }

    #[test]
    fn a_line_comes_once_the_limits_are_known_then_for_changes_apart() {
        // Nothing before the title's own limits are read.
        assert!(!worth_saying(u64::MAX, 5, true, false));
        // The first line as soon as they are, changed or not.
        assert!(worth_saying(u64::MAX, 5, false, true));
        // Then only for a change, and not sooner than SAY_EVERY frames.
        assert!(!worth_saying(5, 5 + SAY_EVERY, false, true));
        assert!(!worth_saying(5, 4 + SAY_EVERY, true, true));
        assert!(worth_saying(5, 5 + SAY_EVERY, true, true));
    }

    #[test]
    fn a_step_that_wavers_around_a_boundary_leaves_the_limits_where_they_are() {
        assert_eq!(settled(275, 275), 275);
        assert_eq!(settled(275, 300), 300);
        assert_eq!(settled(275, 250), 250);
        assert_eq!(settled(100, 400), 400);
        // Under a step away it stays (the percentages come in whole steps, so only an equal one).
        assert_eq!(settled(275, 280), 275);
        assert_eq!(settled(275, 260), 275);
    }

    #[test]
    fn a_limit_scales_from_the_titles_own_value_and_not_from_what_was_written() {
        assert_eq!(scaled(128, 100), 128);
        assert_eq!(scaled(128, 300), 384);
        assert_eq!(scaled(512, 275), 1408);
        assert_eq!(scaled(0, 300), 0);
        assert_eq!(scaled(u32::MAX, 300), u32::MAX - 1);
        // The title holds what was written: its own value is the one remembered.
        assert_eq!(own_of(384, 384, 128), 128);
        // It holds something else: that is its own now (the first look, or it changed it).
        assert_eq!(own_of(128, u32::MAX, 0), 128);
        assert_eq!(own_of(96, 384, 128), 96);
    }

    #[test]
    fn the_environment_asks_for_the_titles_limits_a_percentage_or_the_frame_rates() {
        assert_eq!(asked_for(None), Asked::Auto);
        assert_eq!(asked_for(Some("auto")), Asked::Auto);
        assert_eq!(asked_for(Some("off")), Asked::Off);
        assert_eq!(asked_for(Some(" 0 ")), Asked::Off);
        assert_eq!(asked_for(Some("100")), Asked::Off);
        assert_eq!(asked_for(Some("300")), Asked::Percent(300));
        assert_eq!(asked_for(Some("50")), Asked::Percent(100));
        assert_eq!(asked_for(Some("5000")), Asked::Percent(MOST));
        assert_eq!(asked_for(Some("fast")), Asked::Auto);
    }

    /// The title's memory, held as the frame does: its own values are kept
    /// through what is written over them and through a change of its own.
    #[test]
    fn what_is_written_over_the_titles_values_starts_from_its_own_each_frame() {
        // One thread at a time on the statics: the only test that uses them.
        let mut limit: u32 = 128;
        let address = std::ptr::from_mut(&mut limit) as usize;
        OWN[0].store(0, Relaxed);
        WROTE[0].store(u32::MAX, Relaxed);
        // SAFETY: `limit` is alive through the calls.
        unsafe {
            hold(0, address, |own| scaled(own, 300));
            assert_eq!((limit, OWN[0].load(Relaxed)), (384, 128));
            // The next frame it still holds what was written: 300% of its own again, not of 384.
            hold(0, address, |own| scaled(own, 300));
            assert_eq!((limit, OWN[0].load(Relaxed)), (384, 128));
            // Back to its own.
            hold(0, address, |own| scaled(own, 100));
            assert_eq!(limit, 128);
            // The title changes its limit itself: that is its own from then on.
            limit = 96;
            hold(0, address, |own| scaled(own, 300));
            assert_eq!((limit, OWN[0].load(Relaxed)), (288, 96));
        }
    }
}
