import { getLanguage, t } from './i18n'

// The native launcher sends these formatted status strings over IPC. Localize
// known messages for display only; the diagnostic log still receives the original.
const formattedMessages: readonly [RegExp, string][] = [
  [/^Custom, up to (\d+) GB\.$/, 'Custom, up to {0} GB.'],
  [/^Custom and small \(up to (\d+) GB\)\. Shader preparation and the game can crash with 0xC0000005 \/ 0xC0000409 when it runs out\.$/, 'Custom and small (up to {0} GB). Shader preparation and the game can crash with 0xC0000005 / 0xC0000409 when it runs out.'],
  [/^(.*)\. VODKA is tuned and tested on NVIDIA only; AMD cards often crash in the shader compiler\. LarpCity has a separate AMD build\.$/, '{0}. VODKA is tuned and tested on NVIDIA only; AMD cards often crash in the shader compiler. LarpCity has a separate AMD build.'],
  [/^(.*)\. VODKA is tuned and tested on NVIDIA only\.$/, '{0}. VODKA is tuned and tested on NVIDIA only.'],
  [/^Version ([\d.]+)\. Older than ([\d.]+): update for DLSS 4 \/ Frame Generation and fewer driver resets\.$/, 'Version {0}. Older than {1}: update for DLSS 4 / Frame Generation and fewer driver resets.'],
  [/^Version ([\d.]+)\.$/, 'Version {0}.'],
  [/^Matches the recommendation for (\d+) GB: (.+)\.$/, 'Matches the recommendation for {0} GB: {1}.'],
  [/^Recommended for (\d+) GB: (.+)\.$/, 'Recommended for {0} GB: {1}.'],
  [/^Missing: (.+)\. Re-copy your game dump\.$/, 'Missing: {0}. Re-copy your game dump.'],
  [/^(.+) running: it can swap triggers and bumpers or send each button twice\. Close it while playing \(VODKA reads Xbox, PlayStation and most pads directly\)\.$/, '{0} running: it can swap triggers and bumpers or send each button twice. Close it while playing (VODKA reads Xbox, PlayStation and most pads directly).'],
  [/^(.+) running: its overlay can crash Frame Generation or cost frames\. Close it if you have problems\.$/, '{0} running: its overlay can crash Frame Generation or cost frames. Close it if you have problems.'],
  [/\b(\d+) GB RAM: 16 GB or more is needed; keep the pagefile System Managed and close other apps\./, '{0} GB RAM: 16 GB or more is needed; keep the pagefile System Managed and close other apps.'],
  [/\b(\d+) GB RAM\./, '{0} GB RAM.'],
  [/Only (\d+) GB free on the shader cache drive: keep at least 20 GB free\.$/, 'Only {0} GB free on the shader cache drive: keep at least 20 GB free.'],
  [/\b(\d+) GB free on the shader cache drive\.$/, '{0} GB free on the shader cache drive.'],
  [/^Fetching checksums for v([^\s]+)…$/, 'Fetching checksums for v{0}…'],
  [/^Downloading VODKA v([^\s]+)…$/, 'Downloading VODKA v{0}…'],
  [/^Installing VODKA v([^\s]+)…$/, 'Installing VODKA v{0}…'],
  [/^Updated to v([^\s]+) — restarting VODKA…$/, 'Updated to v{0} — restarting VODKA…'],
  [/^Verifying (.+)$/, 'Verifying {0}'],
  [/^System managed, but only ([\d.]+) GB free on (.+?) — Windows needs ~20 GB free to grow the pagefile or the game can crash with os error 1455\.$/, "System managed, but only {0} GB free on {1} — Windows needs ~20 GB free to grow the pagefile or the game can crash with os error 1455."],
  [/^Custom and small \(up to (\d+) GB; commit limit ~(\d+) GB\)\. The game and shader compiler can crash with os error 1455 \/ 0xC0000409 when commit runs out\.$/, "Custom and small (up to {0} GB; commit limit ~{1} GB). The game and shader compiler can crash with os error 1455 / 0xC0000409 when commit runs out."],
  [/^Found (\d+) foreign file\(s\) in shader-replace \(Victory \/ ReVictory shader pack detected via \.shader-pack-version\)\. Foreign shader packs use a different layout and cause missing pipelines \/ a black 3D world\.$/, "Found {0} foreign file(s) in shader-replace (Victory / ReVictory shader pack detected via .shader-pack-version). Foreign shader packs use a different layout and cause missing pipelines / a black 3D world."],
  [/^Found (\d+) unrecognized file\(s\) in shader-replace \((\d+) foreign \.dxil\)\. Mixing shader packs from other forks \(Victory, LarpCity, etc\.\) causes missing pipelines and a black 3D world\.$/, "Found {0} unrecognized file(s) in shader-replace ({1} foreign .dxil). Mixing shader packs from other forks (Victory, LarpCity, etc.) causes missing pipelines and a black 3D world."],
  [/^Found (\d+) unrecognized extra file\(s\) in shader-replace\. Clean them so only VODKA's shipped shaders remain\.$/, "Found {0} unrecognized extra file(s) in shader-replace. Clean them so only VODKA's shipped shaders remain."],
  [/^Clean \((\d+) VODKA shader files, no foreign shader packs\)\.$/, "Clean ({0} VODKA shader files, no foreign shader packs)."],
  [/^Removed (\d+) foreign file\(s\) from shader-replace\. Run Prepare Shaders once if needed\.$/, "Removed {0} foreign file(s) from shader-replace. Run Prepare Shaders once if needed."],
  [/^Downloading (.+)$/, "Downloading {0}"],
  [/^SHA-256 mismatch: (.+) does not match a file for (.+)$/, "SHA-256 mismatch: {0} does not match a file for {1}"],
  [/^SHA-256 mismatch for (.+)\. Expected (.+), received (.+)$/, "SHA-256 mismatch for {0}. Expected {1}, received {2}"],
  [/^Select an existing \.(ini|dll) file$/, 'Select an existing .{0} file'],
  [/^Imported (\d+) save files\./, 'Imported {0} save files.'],
  [/ Your previous VODKA saves were kept in (.+)\.$/, ' Your previous VODKA saves were kept in {0}.'],
]

export function backendText(source: string): string {
  if (getLanguage() === 'en') return source
  if (/^Could not read a valid header from .*\. Check the game folder and verify the executable\.$/.test(source)) {
    return t('Check the game folder and verify the executable.')
  }
  let text = t(source)
  for (const [pattern, template] of formattedMessages) {
    text = text.replace(pattern, (_full, ...args: unknown[]) => {
      const values = args.slice(0, -2).map(String)
      if (template.startsWith('Recommended for ') || template.startsWith('Matches the recommendation ')) {
        values[1] = t(values[1])
      }
      return t(template, ...values)
    })
  }
  return text
}
