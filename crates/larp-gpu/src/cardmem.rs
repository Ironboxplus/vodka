//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

pub(crate) mod placeline;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::RayReconstruction
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
    placed: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0, placed: 0 });

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none.
fn look() -> (Option<Figures>, u64) {
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut l);
    (l.figures, l.heaps)
}

fn refresh_look(l: &mut Look) {
    let frame = crate::frame::current();
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return;
    }
    let asked = ASKED.load(Relaxed);
    l.figures = crate::host::host().and_then(|h| h.video_memory()).map(|[system, used, ..]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
    });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    l.placed = 0;
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    let _g = GOVERN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let max_shed = u64::from(MOST_TEXTURE_DROP).saturating_sub(u64::from(levels));
    let cur_shed = SHED.load(Relaxed);
    if cur_shed > max_shed {
        SHED.store(max_shed, Relaxed);
    }
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses: the player's, and those the layer takes off itself while the
/// card's memory is past its budget ([`govern`]).
pub fn texture_drop() -> u32 {
    (TEXTURE_DROP.load(Relaxed) + SHED.load(Relaxed)).min(u64::from(MOST_TEXTURE_DROP)) as u32
}

/// The levels the layer takes off the streamed textures by itself, past the
/// player's ([`govern`]).
static SHED: AtomicU64 = AtomicU64::new(0);

/// Whether [`govern`] acts: the player's choice ([`ask_shed`]), off unless
/// asked for.
static SHED_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's choice (`larp_game::settings` `Target::TextureAuto`, the
/// `texture_auto` option or `LARP_CARD_SHED`): whether the layer takes
/// levels off the streamed textures by itself while the card's memory is
/// past its budget ([`govern`]). Turned off, what it took off comes back.
pub fn ask_shed(on: bool) {
    let mut g = GOVERN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    SHED_ASKED.store(on, std::sync::atomic::Ordering::Release);
    if !on {
        SHED.store(0, Relaxed);
        // Reset hysteresis/lock state while preserving `g.base` so a future
        // re-enable starts cleanly without stale relapse locks or timers.
        g.over_since = None;
        g.under_since = None;
        g.stepped = None;
        g.restored = None;
        g.locked = false;
        g.said_none_left = false;
    }
}

/// What the system moved to the PC's memory before it counts as a spill:
/// the runtime's and the driver's own share there moves by less.
const SPILL_LEAST: u64 = 512 << 20;
/// How long the use is past the budget before a level is taken off, and how
/// long after one before the next: the title drops levels through its own
/// jobs, over seconds, and slower at the frame rate a spill leaves.
const OVER_FOR: Duration = Duration::from_secs(3);
const STEP_EVERY: Duration = Duration::from_secs(20);
/// The room under the target, and how long it has held, before a level
/// taken off is given back; and how soon after that a new spill says the
/// room was not there, so nothing more is given back in this run.
const RESTORE_ROOM: u64 = 1 << 30;
const UNDER_FOR: Duration = Duration::from_secs(120);
const RELAPSE: Duration = Duration::from_secs(90);

/// [`govern`]'s state between its looks.
struct Govern {
    /// The least seen of the PC's shared memory in use that no pool of the
    /// layer's names (`u64::MAX`: none seen): what is there by itself.
    base: u64,
    over_since: Option<Instant>,
    under_since: Option<Instant>,
    stepped: Option<Instant>,
    restored: Option<Instant>,
    locked: bool,
    said_none_left: bool,
}

static GOVERN: Mutex<Govern> = Mutex::new(Govern {
    base: u64::MAX,
    over_since: None,
    under_since: None,
    stepped: None,
    restored: None,
    locked: false,
    said_none_left: false,
});

/// Whether the card's memory is past what it holds: the use is over the
/// budget, or it is at the target and the system has moved `spilled` bytes
/// of it to the PC's memory. The second is the state a run stays in: what
/// the system moved off the card is no longer in the card's count, so that
/// count sits just under the budget while frames take a second each.
fn past_budget(f: Figures, spilled: u64) -> bool {
    f.used > f.budget || (f.used >= f.target() && spilled > SPILL_LEAST)
}

/// Once a second (`crate::hostmem` `second`), with the system's figures of
/// both memory groups: while the card's memory is past its budget
/// ([`past_budget`]) the streamed textures are asked a level coarser, then
/// another ([`texture_drop`]; the title sheds them through its own jobs),
/// so that the use comes back under the budget and the system brings back
/// what it moved off the card. Without this nothing gave anything up once
/// the use was over: the caches were long dropped, the title's demand is
/// the title's, and the run stayed at a frame a second until it was closed.
/// A level is given back after [`UNDER_FOR`] with [`RESTORE_ROOM`] to
/// spare, once; a spill soon after that keeps the rest for the run. Only
/// where the player asked for it ([`ask_shed`]).
pub(crate) fn govern(groups: Option<[[u64; 4]; 2]>) {
    let Some([own, shared]) = groups else { return };
    let named = crate::hostmem::now().total(crate::hostmem::Place::Pc);
    let unnamed = shared[1].saturating_sub(named);
    let mut g = GOVERN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Keep tracking baseline shared-memory usage even while `texture_auto` is
    // off so enabling it live during an active VRAM spill sees the real spill.
    g.base = g.base.min(unnamed);
    if !SHED_ASKED.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let asked = ASKED.load(Relaxed);
    let f = Figures { budget: if asked == 0 { own[0] } else { own[0].min(asked) }, system: own[0], used: own[1] };
    let spilled = unnamed - g.base;
    let now = Instant::now();
    let mb = |b: u64| b >> 20;
    if past_budget(f, spilled) {
        g.under_since = None;
        if g.over_since.is_none() {
            g.over_since = Some(now);
            if g.restored.is_some_and(|r| now.duration_since(r) < RELAPSE) {
                g.locked = true;
            }
            tracing::warn!(
                "card memory: past the budget: {} MB in use on the card of a budget of {} MB, and about {} MB the system \
                 moved to the PC's memory",
                mb(f.used),
                mb(f.budget),
                mb(spilled)
            );
        }
        let since = g.over_since.unwrap_or(now);
        if now.duration_since(since) < OVER_FOR || g.stepped.is_some_and(|s| now.duration_since(s) < STEP_EVERY) {
            return;
        }
        let (player, shed) = (TEXTURE_DROP.load(Relaxed), SHED.load(Relaxed));
        if player.saturating_add(shed) < u64::from(MOST_TEXTURE_DROP) {
            SHED.store(shed + 1, Relaxed);
            g.stepped = Some(now);
            tracing::warn!(
                "card memory: still past the budget ({} of {} MB, about {} MB moved off the card): streamed textures \
                 now {} levels below the title's choice until there is room again (the texture_auto option)",
                mb(f.used),
                mb(f.budget),
                mb(spilled),
                player + shed + 1
            );
        } else if !g.said_none_left {
            g.said_none_left = true;
            tracing::warn!(
                "card memory: still past the budget ({} of {} MB, about {} MB moved off the card) with the streamed \
                 textures at their coarsest: nothing more of the layer's can be given up",
                mb(f.used),
                mb(f.budget),
                mb(spilled)
            );
        }
        return;
    }
    if g.over_since.take().is_some() {
        g.said_none_left = false;
        tracing::info!(
            "card memory: back under the budget: {} of {} MB on the card, about {} MB still in the PC's memory",
            mb(f.used),
            mb(f.budget),
            mb(spilled)
        );
    }
    let cur_shed = SHED.load(Relaxed);
    if cur_shed == 0 || g.locked || f.used + RESTORE_ROOM > f.target() || spilled > SPILL_LEAST / 2 {
        g.under_since = None;
        return;
    }
    let since = *g.under_since.get_or_insert(now);
    if now.duration_since(since) >= UNDER_FOR {
        let shed = cur_shed.saturating_sub(1);
        SHED.store(shed, Relaxed);
        (g.restored, g.under_since) = (Some(now), None);
        tracing::info!(
            "card memory: {} MB to spare under the target for {} s: streamed textures back to {} levels below the \
             title's choice",
            mb(f.target() - f.used),
            UNDER_FOR.as_secs(),
            TEXTURE_DROP.load(Relaxed) + shed
        );
    }
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        "not in effect: the title's band choice is not the layer's on this build".to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look) = look() else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    f.used + grown + bytes <= f.target()
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget ([`placement_cap`]). Copies are made as
/// the world loads, before its textures and targets are on the card: the
/// fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    let mut look = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut look);
    let Some(f) = look.figures else { return true };
    if bytes > placement_room_since(f, look.placed, upscaler_on()) {
        return false;
    }
    look.placed += bytes;
    true
}

fn placement_room_since(f: Figures, placed: u64, upscaler: bool) -> u64 {
    placement_cap(f.budget, upscaler).saturating_sub(f.used.saturating_add(placed))
}

/// What the copies leave on a card under [`SHARE_UNDER`] for Ray
/// Reconstruction or frame generation, past the fifth: their own targets
/// and input copies, and what NGX and Streamline make for themselves, which
/// no pool names. An estimate, not a measurement: at a 1440p render the
/// guides are about 100 MB and frame generation's input copies 30 to 45 MB
/// a frame held, and the runtimes' own share is not reported.
const UPSCALER_ROOM: u64 = 512 << 20;

/// The use the copies placed on the card may bring the card's to: four
/// fifths of the budget, less [`UPSCALER_ROOM`] on a card under
/// [`SHARE_UNDER`] with Ray Reconstruction or frame generation on. A copy
/// past it is placed in the PC's memory, which costs reads over the bus;
/// past the budget the system pages and the device is removed.
fn placement_cap(budget: u64, upscaler: bool) -> u64 {
    let cap = budget / 10 * 8;
    if upscaler && budget < SHARE_UNDER { cap.saturating_sub(UPSCALER_ROOM) } else { cap }
}

/// Whether Ray Reconstruction or frame generation is on, so takes card
/// memory of its own ([`placement_cap`]).
fn upscaler_on() -> bool {
    crate::rr::ready() || crate::dlssfg::generated_each() > 0
}

fn placement_room() -> u64 {
    let mut look = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut look);
    look.figures.map_or(0, |f| placement_room_since(f, look.placed, upscaler_on()))
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| parse_alias_share_override(std::env::var_os("LARP_ALIAS_SHARE").as_deref()));
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| f.budget < SHARE_UNDER)),
    })
}

/// Parses `LARP_ALIAS_SHARE` using standard switch words (case-insensitive,
/// surrounding whitespace ignored; `larpcity/larp#5653`).
fn parse_alias_share_override(value: Option<&std::ffi::OsStr>) -> Option<bool> {
    let raw = value?;
    let trimmed = raw.to_string_lossy();
    let word = trimmed.trim();
    if word.is_empty() {
        return None;
    }
    if word.eq_ignore_ascii_case("1")
        || word.eq_ignore_ascii_case("true")
        || word.eq_ignore_ascii_case("on")
        || word.eq_ignore_ascii_case("yes")
    {
        Some(true)
    } else if word.eq_ignore_ascii_case("0")
        || word.eq_ignore_ascii_case("false")
        || word.eq_ignore_ascii_case("off")
        || word.eq_ignore_ascii_case("no")
    {
        Some(false)
    } else {
        tracing::warn!(value = %word, "LARP_ALIAS_SHARE: unrecognized switch word; using automatic VRAM rule");
        None
    }
}

/// Whether the card's budget is under [`SHARE_UNDER`] (e.g. 8 GB GPUs),
/// independent of `LARP_ALIAS_SHARE`: used to pick smaller streamed-texture
/// pool blocks to curb heap slack and WDDM paging near the VRAM budget.
pub(crate) fn tight_budget() -> bool {
    static TIGHT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match TIGHT.get() {
        Some(&tight) => tight,
        None => figures().is_some_and(|f| *TIGHT.get_or_init(|| f.budget < SHARE_UNDER)),
    }
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        format!(
            "; the streamed textures' heaps: {blocks} blocks ({} MB pooled), {} MB in heaps of one texture",
            mb(pooled),
            mb(all.saturating_sub(pooled))
        )
    });
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    /// A Series S-like budget: what the system gives an 8 GB card.
    const EIGHT_GB_BUDGET: u64 = 71 * GIB / 10;

    #[test]
    fn an_eight_gb_card_keeps_room_for_the_upscaler_and_frame_generation() {
        let plain = placement_cap(EIGHT_GB_BUDGET, false);
        let upscaled = placement_cap(EIGHT_GB_BUDGET, true);
        assert_eq!(plain, EIGHT_GB_BUDGET / 10 * 8, "with neither on, as before");
        assert_eq!(plain - upscaled, UPSCALER_ROOM);
        let f = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: 4 * GIB };
        assert_eq!(placement_room_since(f, 0, true), upscaled - 4 * GIB);
        assert_eq!(placement_room_since(f, 0, false), plain - 4 * GIB);
        // A placement that fits under four fifths but eats the upscaler's room is refused.
        let f = Figures { used: upscaled, ..f };
        assert_eq!(placement_room_since(f, 0, true), 0);
        assert!(placement_room_since(f, 0, false) >= UPSCALER_ROOM);
    }

    #[test]
    fn cards_with_room_place_as_before_with_the_upscaler_on() {
        for budget in [SHARE_UNDER, 15 * GIB, 16 * GIB, 22 * GIB, 24 * GIB] {
            assert_eq!(placement_cap(budget, true), budget / 10 * 8, "budget {} MB", budget >> 20);
            assert_eq!(placement_cap(budget, false), budget / 10 * 8);
        }
    }

    #[test]
    fn a_spill_is_past_the_budget_though_the_cards_count_is_under_it() {
        let f = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: EIGHT_GB_BUDGET + 1 };
        assert!(past_budget(f, 0), "over the budget by the card's own count");
        // The state a run stays in: the count just under the budget, the rest moved off.
        let f = Figures { used: EIGHT_GB_BUDGET - (64 << 20), ..f };
        assert!(past_budget(f, 2 * GIB));
        assert!(!past_budget(f, SPILL_LEAST), "the runtime's own share of the PC's memory is no spill");
        // With room on the card, what lies in the PC's memory was placed there.
        let f = Figures { used: 4 * GIB, ..f };
        assert!(!past_budget(f, 2 * GIB));
    }

    #[test]
    fn the_target_is_unchanged_by_the_upscaler_room() {
        let f = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: 0 };
        assert_eq!(f.target(), EIGHT_GB_BUDGET - EIGHT_GB_BUDGET / 16);
    }
}
