//! Import a whole save tree on the destination volume. Only the final two
//! renames touch active saves. A failed second rename rolls the first one back.

use std::{
    fs, io,
    path::{Path, PathBuf},
    time::SystemTime,
};

use anyhow::{Context, Result, bail, ensure};

pub(crate) const TITLE: &str = "7952987A";

fn linked(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Directory junctions can report is_dir() too.
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(windows))]
    metadata.is_symlink()
}

fn plain_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.is_dir() && !linked(&m))
}

fn data_file(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.is_file() && !linked(&m) && m.len() > 0)
}

// Discovery is best effort. Import separately requires every entry to copy.
fn entries(dir: &Path) -> impl Iterator<Item = fs::DirEntry> {
    fs::read_dir(dir).into_iter().flatten().flatten()
}

/// Recognize the legacy blobs and committed version layout in xgamesave.
/// This checks for story data, not the contents of any individual save.
fn has_story_data(slot: &fs::DirEntry) -> bool {
    let name = slot.file_name();
    let name = name.to_string_lossy();
    if !name.starts_with("SARC") || name.contains('.') || !plain_dir(&slot.path()) {
        return false;
    }
    entries(&slot.path()).any(|entry| {
        let file = entry.file_name();
        let file = file.to_string_lossy();
        if !name.contains('~') {
            return !file.contains('.') && data_file(&entry.path());
        }
        file.strip_prefix('v').is_some_and(|n| {
            !n.starts_with('0') && n.bytes().all(|c| c.is_ascii_digit()) && n.parse::<u64>().is_ok()
        }) && plain_dir(&entry.path())
            && data_file(&entry.path().join("manifest"))
            && data_file(&entry.path().join("0"))
    })
}

pub(crate) fn story_slots(saves: &Path) -> (usize, u64) {
    let mut slots = 0;
    let mut newest = 0;
    if !plain_dir(saves) {
        return (0, 0);
    }
    for profile in entries(saves).filter(|e| plain_dir(&e.path())) {
        for title in entries(&profile.path()).filter(|e| plain_dir(&e.path())) {
            for slot in entries(&title.path()).filter(has_story_data) {
                slots += 1;
                let time = slot
                    .metadata()
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_secs());
                newest = newest.max(time);
            }
        }
    }
    (slots, newest)
}

fn copy_tree(from: &Path, to: &Path) -> Result<u64> {
    // A mapped drive and its UNC path need not canonicalize alike. Never
    // descend into our own randomly named staging folder through an alias.
    let staging_name = to.parent().and_then(Path::file_name);
    let mut pending = vec![(from.to_owned(), to.to_owned())];
    let mut copied = 0;
    while let Some((dir, dest)) = pending.pop() {
        fs::create_dir(&dest)?;
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let target = dest.join(entry.file_name());
            // DirEntry::metadata does not follow symlinks.
            let metadata = entry.metadata()?;
            if linked(&metadata) || !(metadata.is_file() || metadata.is_dir()) {
                bail!(
                    "Choose a plain copy of your saves without links or special files. Found {}",
                    entry.path().display()
                );
            }
            if metadata.is_dir() {
                ensure!(
                    Some(entry.file_name().as_os_str()) != staging_name,
                    "Choose a save folder separate from the current VODKA saves."
                );
                pending.push((entry.path(), target));
            } else {
                fs::copy(entry.path(), target)
                    .with_context(|| format!("Copying {}", entry.path().display()))?;
                copied += 1;
            }
        }
    }
    Ok(copied)
}

pub(crate) fn import_saves(source: &Path, data_dir: &Path) -> Result<String> {
    let saves = source.join(TITLE).join("saves");
    ensure!(
        plain_dir(&saves),
        "Choose a data folder with a regular saves directory: {}",
        source.display()
    );
    let from = fs::canonicalize(saves)?;
    let title = crate::config::data_dir(data_dir)?.join(TITLE);
    let to = title.join("saves");

    // Check the nearest existing ancestor before creating a directory that
    // could be inside the source. Resolve aliases in either direction.
    let parent = title
        .ancestors()
        .find(|p| p.exists())
        .context("Missing destination drive")?;
    if fs::canonicalize(parent)?.starts_with(&from)
        || (to.try_exists()? && from.starts_with(fs::canonicalize(&to)?))
    {
        bail!("Choose a save folder separate from the current VODKA saves.");
    }
    fs::create_dir_all(&title)?;
    let staging = tempfile::tempdir_in(&title)?;
    let staged = staging.path().join("saves");
    let copied = copy_tree(&from, &staged).context("Copying the saves")?;
    ensure!(
        story_slots(&staged).0 > 0,
        "No story saves in {}",
        source.display()
    );

    let backup = install_staged_saves(&staged, &title)?;
    let note = backup.map_or_else(String::new, |path| {
        format!(
            " Your previous VODKA saves were kept in {}.",
            path.display()
        )
    });
    Ok(format!("Imported {copied} save files.{note}"))
}

fn install_staged_saves(staged: &Path, title: &Path) -> Result<Option<PathBuf>> {
    let to = title.join("saves");
    let backup = match fs::symlink_metadata(&to) {
        Ok(metadata) => {
            ensure!(
                metadata.is_dir() && !linked(&metadata),
                "Cannot replace {}. The active saves must be a regular directory.",
                to.display()
            );
            let stamp = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let backup = title.join(format!("saves-backup-{stamp}"));
            ensure!(
                !backup.try_exists()?,
                "Backup already exists. Please retry the import."
            );
            fs::rename(&to, &backup).with_context(|| format!("Backing up {}", to.display()))?;
            Some(backup)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).context("Checking the current saves"),
    };
    install_or_restore(staged, &to, backup.as_deref())?;
    Ok(backup)
}

fn install_or_restore(staged: &Path, to: &Path, backup: Option<&Path>) -> Result<()> {
    if let Err(error) = fs::rename(staged, to) {
        if let Some(backup) = backup {
            fs::rename(backup, to).with_context(|| {
                format!(
                    "Import failed ({error}). Restore your previous saves from {}",
                    backup.display()
                )
            })?;
        }
        return Err(error).context("Installing the imported saves");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEGACY: &str = "saves/profile/game/SARC0001/save";

    fn write(path: &Path, bytes: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    fn assert_unchanged(title: &Path) {
        assert_eq!(fs::read(title.join(LEGACY)).unwrap(), b"original");
        // No displaced saves, backups, or abandoned staging directories.
        assert_eq!(fs::read_dir(title).unwrap().count(), 1);
    }

    #[test]
    fn only_live_story_slots_are_discovered_and_imported() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        let saves = source.join(TITLE).join("saves");
        let game = saves.join("profile/game");
        let current = temp.path().join("current");
        let title = current.join(TITLE);
        write(&title.join(LEGACY), b"original");

        write(&game.join("SARC0001/.display"), b"slot");
        write(&game.join("SARC0001/save"), b"");
        write(&game.join("settings"), b"unrelated");
        write(&game.join("SARC0002~x/v1/0"), b"no manifest");
        write(&game.join("SARC0003~x/v1/manifest"), b"no blob");
        for version in ["SARC0004~x.gone/v1", "SARC0005~x/v1.new", "SARC0006~x/v01"] {
            write(&game.join(version).join("0"), b"unused");
            write(&game.join(version).join("manifest"), b"unused");
        }
        assert_eq!(story_slots(&saves).0, 0);
        assert!(import_saves(&source, &current).is_err());
        assert_unchanged(&title);

        write(&game.join("SARC0001/save"), b"legacy");
        assert_eq!(story_slots(&saves).0, 1);
        import_saves(&source, &current).unwrap();
        assert_eq!(fs::read(title.join(LEGACY)).unwrap(), b"legacy");
        assert_eq!(
            fs::read(source.join(TITLE).join(LEGACY)).unwrap(),
            b"legacy"
        );
    }

    #[test]
    fn repeated_imports_keep_each_previous_tree() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        let current = temp.path().join("current");
        let title = current.join(TITLE);
        for data in [b"first", b"other", b"final"] {
            write(&source.join(TITLE).join(LEGACY), data);
            let message = import_saves(&source, &current).unwrap();
            assert_eq!(message.contains("saves-backup-"), data != b"first");
            assert_eq!(fs::read(title.join(LEGACY)).unwrap(), data);
        }

        let mut backups: Vec<_> = fs::read_dir(&title)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p != &title.join("saves"))
            .map(|p| fs::read(p.join("profile/game/SARC0001/save")).unwrap())
            .collect();
        backups.sort();
        assert_eq!(backups, [b"first".to_vec(), b"other".to_vec()]);
    }

    #[test]
    fn empty_or_overlapping_sources_leave_active_saves_in_place() {
        let temp = tempfile::tempdir().unwrap();
        let current = temp.path().join("current");
        let title = current.join(TITLE);
        let saves = title.join("saves");
        write(&title.join(LEGACY), b"original");
        let empty = temp.path().join("empty");
        fs::create_dir_all(empty.join(TITLE).join("saves")).unwrap();
        for source in [&empty, &current] {
            assert!(import_saves(source, &current).is_err());
            assert_unchanged(&title);
        }

        let nested = saves.join("nested");
        assert!(import_saves(&current, &nested).is_err());
        assert!(!nested.exists());
        write(&nested.join(TITLE).join(LEGACY), b"nested");
        assert!(import_saves(&nested, &current).is_err());
        assert_unchanged(&title);
    }

    #[test]
    fn failed_install_restores_the_backup() {
        let temp = tempfile::tempdir().unwrap();
        let title = temp.path();
        write(&title.join(LEGACY), b"original");
        let error = install_staged_saves(&title.join("missing"), title).unwrap_err();
        assert!(error.to_string().contains("Installing the imported saves"));
        assert_unchanged(title);
    }

    #[test]
    fn failed_rollback_keeps_and_identifies_the_backup() {
        let temp = tempfile::tempdir().unwrap();
        let title = temp.path();
        let backup = title.join("saves-backup-test");
        let active = title.join("saves");
        write(&backup.join("old"), b"original");
        // Simulate another writer recreating the active tree during the swap.
        write(&active.join("new"), b"other");
        let error = install_or_restore(&title.join("missing"), &active, Some(&backup)).unwrap_err();
        assert!(error.to_string().contains(&backup.display().to_string()));
        assert_eq!(fs::read(backup.join("old")).unwrap(), b"original");
        assert_eq!(fs::read(active.join("new")).unwrap(), b"other");
    }

    #[cfg(windows)]
    #[test]
    fn locked_source_file_does_not_displace_current_saves() {
        use std::os::windows::fs::OpenOptionsExt;

        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        let slot = source.join(TITLE).join(LEGACY);
        write(&slot, b"valid");
        let _lock = fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(slot)
            .unwrap();
        let current = temp.path().join("current");
        let title = current.join(TITLE);
        write(&title.join(LEGACY), b"original");
        let error = import_saves(&source, &current).unwrap_err();
        assert!(error.to_string().contains("Copying the saves"));
        assert_unchanged(&title);
    }

    #[cfg(unix)]
    #[test]
    fn linked_source_entry_is_rejected_without_following_it() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        let current = temp.path().join("current");
        let title = current.join(TITLE);
        write(&title.join(LEGACY), b"original");
        write(&source.join(TITLE).join(LEGACY), b"valid");
        std::os::unix::fs::symlink(&source, source.join(TITLE).join("saves/loop")).unwrap();
        assert!(import_saves(&source, &current).is_err());
        assert_unchanged(&title);
    }
}
