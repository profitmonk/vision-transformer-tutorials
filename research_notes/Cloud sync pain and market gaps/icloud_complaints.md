# iCloud Drive Complaints: Stuck Sync and Lack of Sync Control

> Method note: In this session, WebFetch could not reach hn.algolia.com, tidbits.com or eclecticlight.co (DNS blocked by the session's network allowlist), and curl to hn.algolia.com was refused by the proxy. Reddit threads also did not appear in any search results. So the findings below come from web-search snippets, not full page reads. Exact view counts, "I have this question too" counts and HN point totals could not be captured. Treat quotes as snippet-level paraphrase and verify them before publication. The current date is November 2026.

## How widespread and persistent are stuck iCloud Drive sync complaints (volume, popularity, dates, 2025-2026 persistence)?

### Takeaway
"Waiting to upload" and "Uploading X items" complaints are a long-running, high-volume pattern. Threads go back to at least 2015-2016 and keep appearing on Apple Community into macOS Tahoe 26 (late 2025 to 2026). No official Apple acknowledgment of a general sync-stall bug was found. Hard numbers on volume (views, me-toos, upvotes) could not be retrieved in this session.

### Cited Findings
**Apple Developer Forums / Apple Community volume (thread counts are the only signal I have)**
- Apple Developer Forums thread "iCloud for Mac is stuck on 'waiting to upload'" (thread 651829) runs to at least 7 pages of replies. The thread ID puts it around 2020. Replies cover causes such as Git repos, Time Machine running at the same time, locked Word files and Emacs temp files. — [Apple Dev Forums p.1](https://developer.apple.com/forums/thread/651829), [p.7](https://developer.apple.com/forums/thread/651829?page=7)
- Many separate Apple Community threads use near-identical titles across a decade: "iCloud Drive Stuck Uploading..." (8372104, c.2018), "iCloud completely stuck on uploading items" (8499761), "iCloud stuck on uploading" (7672660, multi-page, c.2016), "iCloud Drive stuck uploading" (251970081), "iCloud drive stuck on uploading" (251705545), "File stuck uploading to iCloud" (254317411), "Icloud stuck on waiting to upload" (254400153), "Waiting to upload 1 item (iCloud Drive stuck)" (254590821), "iCloud Drive: not syncing files" (254020030), "iCloud Drive stuck at download/upload" (255666453). — [7672660](https://discussions.apple.com/thread/7672660?page=2), [8372104](https://discussions.apple.com/thread/8372104), [8499761](https://discussions.apple.com/thread/8499761), [251970081](https://discussions.apple.com/thread/251970081), [251705545](https://discussions.apple.com/thread/251705545), [254317411](https://discussions.apple.com/thread/254317411), [254400153](https://discussions.apple.com/thread/254400153), [254590821](https://discussions.apple.com/thread/254590821), [254020030](https://discussions.apple.com/thread/254020030), [255666453](https://discussions.apple.com/thread/255666453)
- Threads from 2025-2026, by thread ID in the 2560xxxxx-2562xxxxx range: "iCloud Drive stuck in uploading and downloading" (256070042), "iCloud Sync Broken – Safe Mode, Network Tests, Senior Advisor Attempts All Failed" (256084740), "How do I fix iCloud Drive stuck uploading and blocking file access?" (256095362), "iCloud folder synchronization icon is 'stuck'" (256095229), "iCloud drive stuck on sync" (256096821), "iCloud Drive not completing sync of unknown item" (256133193), "iCloud Drive won't sync, stuck on 'Uploading X items'" (256158466), "Upload to iCloud stuck for days" (256171545), "iCloud Drive is never finished syncing" (256219608). — [256084740](https://discussions.apple.com/thread/256084740), [256096821](https://discussions.apple.com/thread/256096821), [256158466](https://discussions.apple.com/thread/256158466), [256070042](https://discussions-jp-prz.apple.com/thread/256070042), [256095362](https://discussions-jp-prz.apple.com/thread/256095362), [256133193](https://discussions-jp-prz.apple.com/thread/256133193), [256171545](https://discussions-cn-prz.apple.com/thread/256171545), [256219608](https://discussions-jp-prz.apple.com/thread/256219608)
- The title of thread 256084740 is itself telling: "Safe Mode, Network Tests, Senior Advisor Attempts All Failed". Even escalation to an Apple Senior Advisor did not resolve the stall. — [Apple Community](https://discussions.apple.com/thread/256084740)

**macOS Tahoe 26 (2025-2026) persistence**
- An M3 MacBook Air user on macOS 26 reports that the same few files stall on "Uploading X items". A reboot restores sync for a couple of hours, then it stops again. Updating to 26.0.1 did not help. Files over about 2 MB on a synced Desktop get stuck. — [Apple Community 256158466](https://discussions.apple.com/thread/256158466)
- One poster said uploads had been stuck "for MONTHS", and the thread was closed without a fix. A 60 GB upload stalled at "2,53GB of 3,71GB". — [Upload to iCloud stuck for days](https://discussions-cn-prz.apple.com/thread/256171545); [256158466](https://discussions-cn-prz.apple.com/thread/256158466)
- MacRumors users in the macOS Tahoe 26.2 bug-fix thread describe folders stuck in "waiting" or "uploading", and say the issue persisted into the 26.3 beta. — [MacRumors 26.2 thread p.3](https://forums.macrumors.com/threads/macos-tahoe-26-2-bug-fixes-changes-and-more.2474608/page-3)
- A third-party 2026 guide claims a CloudKit bug in 26.4 caused widespread stalls and was fixed in 26.4.1. It is unverified, with no Apple source found. — [Cloudhouse Technologies](https://cloudhousetechnologies.com/blog/how-to-fix-icloud-drive-not-syncing-mac-2026)
- In macOS 26.1, severe lag appeared in Open/Save panels whenever the iCloud Drive root held any items. It was described as a "FileProvider v3 regression" and reported fixed in 26.2 beta 2. — [Apple Dev Forums 806709](https://developer.apple.com/forums/thread/806709)
- An Apple Developer Forums report says Xcode hangs on Loading while iCloud Drive Desktop never finishes syncing, which the poster suspects is a FileProvider issue. — [Apple Dev Forums 837682](https://developer.apple.com/forums/thread/837682)
- Michael Tsai (April 2025, "Abysmal Services") quotes a complaint that iCloud Drive can stop working and freeze the whole machine, and that syncing and search "mostly don't work". — [mjtsai.com](https://mjtsai.com/blog/2025/04/08/abysmal-services/)
- Michael Tsai (Dec 2025): leaving a Pages document in iCloud Drive open can make Spotlight write huge files and hang the Mac. Readers tie it to macOS 26. — [mjtsai.com](https://mjtsai.com/blog/2025/12/02/runaway-spotlight-with-pages-document-on-icloud-drive/)
- Michael Tsai (Sept 2025): iCloud Drive stopped syncing after a Screen Time domain whitelist was applied. — [mjtsai.com](https://mjtsai.com/blog/2025/09/24/screen-time-brokenness/)
- A TidBITS Talk thread (early 2025) reports files that never finish syncing between machines. — [TidBITS Talk](https://talk.tidbits.com/t/icloud-drive-sync-and-options/30361)

**Hacker News**
- "iCloud Drive silently deletes your content" (Sept 2023). A commenter there says they run `killall bird` "a couple times a week whenever iCloud syncing is stuck", and another says "my trust in iCloud Drive" is gone even though they had backups. — [HN 37626273](https://news.ycombinator.com/item?id=37626273), [comment](https://news.ycombinator.com/item?id=37626664)
- "Cloudy with a Chance of Insanity: Unsticking iCloud Drive" (TidBITS article submitted Oct 2023). — [HN 37875943](https://news.ycombinator.com/item?id=37875943)
- "Apple iCloud data loss" (Oct 2023, Sonoma-era): a user reports large amounts of data gone from iCloud on all devices. — [HN 37871251](https://news.ycombinator.com/item?id=37871251)
- "How Apple's iCloud Drive deletes your files without warning" (2015, older). A commenter says a friend "lost gigabytes of data". — [HN 9888153](https://news.ycombinator.com/item?id=9888153)
- "Ask HN: Is iCloud a viable alternative to Dropbox?" (Apr 2024) is mixed. Some say it has worked fine recently, and others still report failed syncs. — [HN 40104547](https://news.ycombinator.com/item?id=40104547)

**MacRumors**
- "'Waiting to Upload' bug on iCloud drive" thread (older, c.2020). — [MacRumors](https://forums.macrumors.com/threads/waiting-to-upload-bug-on-icloud-drive.2272407/)
- "bird process constantly uses 100% of CPU" thread (older). — [MacRumors](https://forums.macrumors.com/threads/bird-process-constantly-uses-100-of-cpu.2059217/)

### Inferences
- The number of near-identical Apple Community threads, continuing into the 256xxxxxx ID range (2025-2026), suggests the problem did not go away with the FileProvider migration in Sonoma (14) or with Tahoe (26). Some new regressions came with FileProvider (26.1 lag, Xcode/Desktop hangs).
- A cottage industry of SEO "fix" blogs and paid tools (LSyncer, Mainspring, Cloudhouse, etc.) has grown around "iCloud waiting to upload" queries. That is an indirect demand signal and an indicator of a market gap.
- The repeated "no explanation" theme shows up in several places: thread titles about an "unknown item", Eclectic Light saying the log is the only way to find stuck files, and `brctl log` redacting names as `<private>`.

### Gaps
- No view counts, "I have this question too" counts, Reddit upvotes or HN point/comment totals were captured, because full-page fetches and the HN Algolia API were blocked. Suggestion: rerun with hn.algolia.com, reddit.com, tidbits.com and eclecticlight.co allowed.
- No Reddit threads surfaced in any search (r/applehelp, r/MacOS, r/iCloud, r/apple), so Reddit volume is unmeasured.
- No official Apple acknowledgment of a general sync-stall bug was found.

## What root causes have been identified?

### Takeaway
Users and analysts point to a handful of recurring triggers. These are a single "poison" file blocking the queue, high-churn developer folders (.git, node_modules), large files, illegal or reserved filenames, competing processes (Time Machine, VPN/security software, Screen Time filters), and the bird/cloudd/FileProvider daemons themselves stalling. Apple gives users no UI that names the offending file.

### Cited Findings
- `bird` and `cloudd` are the daemons that handle iCloud Drive sync. Eclectic Light (2018, older) says "if either service were to become stuck, downloading would come to a halt". — [Eclectic Light 2018](https://eclecticlight.co/2018/04/02/inside-icloud-drive-pushed-updates-that-syncing-feeling/), [Downloading](https://eclecticlight.co/2018/04/04/inside-icloud-drive-downloading/)
- Eclectic Light (Apr 2026): "the more difficult problem is to discover why some files appear to be stuck" and "the best way to identify them is from the log". — [Eclectic Light 2026](https://eclecticlight.co/2026/04/06/understanding-and-testing-icloud/)
- Eclectic Light (2023) says `brctl dump` writes "several MB of opaque information that isn't of any obvious use". — [Eclectic Light 2023](https://eclecticlight.co/2023/07/24/how-to-fix-problems-with-icloud-and-icloud-drive/)
- `brctl log --wait --shorten` hides file names as `<private>`, which makes it hard to tell which file blocks sync. — [MacRumors](https://forums.macrumors.com/threads/bird-process-constantly-uses-100-of-cpu.2059217/) (per search snippet)
- A single unhandled file can block the queue. On Tahoe, one commenter says sync is "running into a file that it can't handle for some reason" and suggests pausing groups of files to find the culprit. — [Apple Community 256158466](https://discussions-cn-prz.apple.com/thread/256158466); also [7672660](https://discussions.apple.com/thread/7672660?page=2)
- The causes listed on Developer Forums thread 651829 are Git repositories, Time Machine backups running at the same time, a Word file locked mid-save and an Emacs temp file. — [Apple Dev Forums 651829](https://developer.apple.com/forums/thread/651829)
- Developer folders: on HN, one commenter says the trigger "seems to be changing hundreds of files at the same time in quick succession before the last set of big changes finished syncing" (in the context of git). — [HN 37626401](https://news.ycombinator.com/item?id=37626401)
- Vendor guides say node_modules, .git and virtualenvs generate heavy file churn that leaves iCloud stuck on "waiting to upload". They also note that iCloud ignores `.gitignore`. Source is a vendor blog selling a sync tool. — [LSyncer](https://lsyncer.syntanea.com/blog/git-repository-icloud-drive/)
- Filenames: reserved names (e.g. "tmp", "Dropbox"), colons and characters like \ / : * ? are cited as blockers. These are third-party guides, not verified against Apple docs. — [LSyncer](https://lsyncer.syntanea.com/blog/icloud-drive-waiting-to-upload-mac/), [Cloudhouse](https://cloudhousetechnologies.com/blog/how-to-fix-icloud-drive-not-syncing-mac-2026)
- Large files: on Tahoe, files over about 2 MB stall, and a 60 GB upload stalled partway. — [256158466](https://discussions.apple.com/thread/256158466), [256171545](https://discussions-cn-prz.apple.com/thread/256171545)
- Network and security software: VPNs and third-party security software are cited, and so is a firewall that reset during the 26.0.1 update. — [254317411](https://discussions.apple.com/thread/254317411), [256160332](https://discussions.apple.com/thread/256160332)
- Throttling: Eclectic Light published a 2024 piece asking whether iCloud throttles data syncing, but the content was not retrievable. — [eclecticlight.co/tag/icloud](https://eclecticlight.co/tag/icloud/page/16/)
- Storage quota: the free 5 GB tier can make sync look stalled. — [256096821](https://discussions.apple.com/thread/256096821)

### Inferences
- The common thread is opacity. Users can't see which item or which constraint (quota, filename, lock, throttle) is blocking sync, so they fall back on trial-and-error bisection.

### Gaps
- Apple has not published any authoritative statement on server-side throttling. The Eclectic Light throttling article could not be read.

## What workarounds do users resort to?

### Takeaway
The standard toolkit is folk remedies: `killall bird`, rebooting or Safe Mode, signing out of iCloud, toggling iCloud Drive, moving files out and back in, renaming or compressing files, `.nosync` suffixes, "Keep Downloaded", and ultimately moving work off iCloud. Several of these carry data-loss risk.

### Cited Findings
- TidBITS (Oct 2023): "When iCloud sync stalls, a simple command often solves the problem": `killall bird`. The author describes it as a non-destructive resync. — [TidBITS](https://tidbits.com/2023/10/12/cloudy-with-a-chance-of-insanity-unsticking-icloud-drive/)
- One HN user runs `killall bird` "a couple times a week". — [HN 37626664](https://news.ycombinator.com/item?id=37626664)
- Eclectic Light suggests moving stuck files out of iCloud Drive to local storage, then moving them back one at a time, and restarting. — [Eclectic Light 2023](https://eclecticlight.co/2023/07/24/how-to-fix-problems-with-icloud-and-icloud-drive/)
- Other reported nudges are renaming, copy-pasting, compressing the file, or clicking the grey cloud icon on a folder. — [Apple Dev Forums 651829](https://developer.apple.com/forums/thread/651829?page=3)
- Some users reboot and, if that fails, try Safe Mode. Signing out and back in "sometimes fixes the issue temporarily". Toggling iCloud Drive off and on "had no visible effect on the queue" for some. — [256096821](https://discussions.apple.com/thread/256096821), [256158466](https://discussions.apple.com/thread/256158466)
- Apple's own guidance in a community thread is to restart, try another network, then disable and re-enable iCloud Drive. — [254400153](https://discussions.apple.com/thread/254400153)
- On Windows, setting "Always keep on this device" got past one stall. — [255666453](https://discussions.apple.com/thread/255666453)
- Disabling Time Machine resolved a blockage for one user. — [Apple Dev Forums 651829](https://developer.apple.com/forums/thread/651829)
- Data-loss risks: turning off iCloud Drive can discard data still waiting to upload, and one user lost files during repeated sync attempts. On HN (2015, older), moving a folder out of iCloud before sync finishes can lose every pending file. — [Apple Dev Forums 651829](https://developer.apple.com/forums/thread/651829?page=5); [HN 9888272](https://news.ycombinator.com/item?id=9888272)
- `.nosync`: renaming `node_modules` to `node_modules.nosync` breaks Node resolution unless you add a symlink. One real-world PR found that `npm ci` replaced the symlink with a real folder and put packages back into iCloud. — [LSyncer](https://lsyncer.syntanea.com/blog/git-repository-icloud-drive/), [GitHub PR](https://github.com/nelson-tech/jcastillo-portfolio/pull/4), [Medium](https://isaiahtaylor.medium.com/how-to-maintain-node-projects-with-icloud-drive-4c6549f7c806)
- Users moving off iCloud: Michael Tsai's "iCloud Drive Contingency" (Jan 2023) and "iCloud Drive, Dropbox, and Proton Drive" (June 2024) posts discuss contingency plans and alternatives. The 2024 post says files often fail to upload promptly and iOS evicts recently downloaded files. — [mjtsai 2023](https://mjtsai.com/blog/2023/01/11/icloud-drive-contingency/), [mjtsai 2024](https://mjtsai.com/blog/2024/06/24/icloud-drive-dropbox-and-proton-drive/)
- Recovery: iCloud.com > Data Recovery / Recover Files, with a 30-day window. This is from an older HN comment. — [HN 9888496](https://news.ycombinator.com/item?id=9888496)

### Inferences
- Several workarounds are terminal commands or destructive toggles, so they are inaccessible to non-technical users and risky for everyone. A tool offering safe, explained recovery (identify the blocking file, retry, export) fills a clear gap.

### Gaps
- I couldn't quantify how many users abandon iCloud Drive for alternatives.

## What control does Apple offer, and what do users say is missing?

### Takeaway
Apple offers coarse controls: Desktop & Documents sync on or off, Optimize Mac Storage on or off, per-app iCloud toggles, and per-item "Keep Downloaded" / "Remove Download" (Sonoma and later). There is no per-folder or per-device selective sync. Desktop & Documents is all-or-nothing, and Optimize Storage eviction is opaque and has caused real data-loss bugs.

### Cited Findings
- Apple support: when you turn off Desktop & Documents, files stay in iCloud Drive and new empty Desktop and Documents folders are created locally. Users perceive this as files vanishing. — [Apple Support HT206985](https://support.apple.com/en-us/ht206985); [Apple Community 255247088](https://discussions.apple.com/thread/255247088)
- There's "no way to selectively have files on your Desktop or Documents synced with iCloud". — [Apple Community 256015700](https://discussions.apple.com/thread/256015700) (2025); [Mainspring guide](https://trymainspring.com/blog/icloud-drive-selective-sync-mac)
- Related user threads include "iCloud sync forced by Sonoma" (255250442) and "Remove Desktop from iCloud on macOS Sonoma" (255581359). — [255250442](https://discussions.apple.com/thread/255250442), [255581359](https://discussions.apple.com/thread/255581359)
- "Keep Downloaded" keeps a local copy but the item is still synced, so it doesn't exclude anything. — [Mainspring](https://trymainspring.com/blog/icloud-drive-selective-sync-mac), [Doghouse Vault](https://doghousevault.com/guides/keep-folder-out-of-icloud-mac)
- Long-running selective sync requests: "iCloud drive selective sync" (7027992, c.2015, older) and "Revisit: iCloud Selective Sync" (251675380, c.2020). The prevailing explanation given there is that "iCloud is not an archival service, it's a syncing service". Critics argue Apple sees cloud storage as sync rather than as extra storage. — [7027992](https://discussions.apple.com/thread/7027992), [251675380](https://discussions.apple.com/thread/251675380)
- Optimize Mac Storage: Eclectic Light (Mar 2024) says it only began working properly in Sonoma. Eviction is tied to disk pressure, and failures can surface months later. Users find the eviction logic opaque. — [Eclectic Light 2024](https://eclecticlight.co/2024/03/11/icloud-drive-in-sonoma-optimise-mac-storage-or-not/), [Mainspring](https://trymainspring.com/blog/icloud-optimize-mac-storage)
- A developer's app files were silently made "dataless" (evicted) when the drive filled up, through Optimize Mac Storage. — [Apple Dev Forums 763378](https://developer.apple.com/forums/thread/763378)
- Sonoma (Oct 2023) "changed iCloud Drive radically". It removed the stub files for evicted items. Some Macs re-downloaded everything, and Eclectic Light warned that local files could be deleted during the conversion. — [Eclectic Light Oct 2023](https://eclecticlight.co/2023/10/25/macos-sonoma-has-changed-icloud-drive-radically/), [Sept 2023](https://eclecticlight.co/2023/09/29/do-you-use-icloud-drive-are-you-intending-to-upgrade-to-sonoma/)
- Sonoma 14.4 bug (Mar 2024): saved file versions were destroyed when a file was evicted, and Apple fixed it in 14.4.1. AppleInsider, TechRadar and iClarified covered it. — [Eclectic Light](https://eclecticlight.co/2024/03/18/serious-bug-in-sonoma-14-4-will-destroy-saved-versions-in-icloud-drive/), [AppleInsider](https://forums.appleinsider.com/discussion/235819/new-macos-sonoma-14-4-bug-kills-file-versions-in-icloud-drive), [TechRadar](https://www.techradar.com/computing/mac-os/mac-users-beware-a-macos-sonoma-144-bug-could-delete-saved-versions-of-files-in-your-icloud-drive), [iClarified](https://www.iclarified.com/93108/macos-sonoma-144-bug-appears-to-erase-saved-file-versions-in-icloud-drive)
- User reports of files vanishing after Sonoma upgrades (14.1.1, 14.6.1) say Time Machine didn't help. These are anecdotal. — [Apple Community 255737975](https://discussions.apple.com/thread/255737975), [Apple Dev Forums 743796](https://developer.apple.com/forums/thread/743796), [255162138](https://discussions.apple.com/thread/255162138)
- Backblaze stopped backing up "cloud-managed" (dataless) iCloud Drive files (Dec 2025). Michael Tsai reports this, and readers attribute it to macOS changes. — [mjtsai.com](https://mjtsai.com/blog/2025/12/19/backblaze-no-longer-backs-up-dropbox/)
- `.nosync` is an informal convention with no documented Apple guarantee. — [LSyncer](https://lsyncer.syntanea.com/blog/git-repository-icloud-drive/)

### Inferences
- What's missing, as users describe it: per-folder and per-device selective sync, excluding subfolders inside Desktop and Documents, exclusion rules (like `.gitignore`), predictable or transparent eviction, and a visible per-file sync status with error reasons.
- Eviction has interacted with data-loss bugs (14.4 versions) and breaks third-party backup (Backblaze), so lack of control is a data-safety issue and not only a convenience one.

### Gaps
- I didn't confirm whether iOS/iPadOS 26 or macOS 26 added any new granular controls. No evidence of new selective-sync features was found in searches.
- I couldn't retrieve Apple's current support doc wording for "Keep Downloaded".
