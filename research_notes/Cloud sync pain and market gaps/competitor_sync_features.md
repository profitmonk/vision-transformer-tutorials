# Competitor Sync Control and Transparency: Dropbox, Google Drive, OneDrive, Sync.com, pCloud, Proton Drive, Box, and Alternatives

Research date: November 2026. Note: help.dropbox.com and mediaatelier.com could not be fetched directly in this session (network allowlist), so Dropbox details come from search-result snippets of official help pages plus secondary sources. Many forum sources date from 2019-2023, and this is flagged where it applies. Coverage of Box (personal), Filen, Tresorit internals, MEGA, Nextcloud, and Seafile is thin. See the Gaps sections.

## Selective sync, files-on-demand, pin/offline, and exclusion rules

### Takeaway
The big three (Dropbox, OneDrive, Google Drive) all offer online-only placeholders plus "keep offline" pinning. Rule-based exclusion (gitignore-style patterns) is mostly absent from mainstream products. Dropbox only has a per-file extended attribute that must be set by hand on each device. Pattern-based ignore files exist mainly in P2P/self-hosted tools (Syncthing `.stignore`, Resilio's ignore list, Tresorit's "advanced sync filters", and reportedly Maestral's `.mignore`). Nothing reviewed offers a server-side, synced, per-device rule set with a UI.

### Cited Findings
- **Dropbox ignore mechanism:** Files are ignored by setting the `com.dropbox.ignored` extended attribute from the terminal: `xattr -w com.dropbox.ignored 1` on macOS, `attr -s` on Linux, and PowerShell `-Stream` on Windows. Ignored files stay in the local Dropbox folder but are not stored on the server. Online-only files, and folders containing them, cannot be ignored. — [Dropbox Help: How to set a file or folder to be ignored](https://help.dropbox.com/sync/ignored-files)
- **Criticism of Dropbox's design:** A 2020 commentary argued that a `.dropboxignore` file would have been better than an xattr, because the server has no knowledge of the attribute, so you have to set it on each device. — [Michael Tsai: Dropbox Ignore Feature in Beta](https://mjtsai.com/blog/2020/01/30/dropbox-ignore-feature-in-beta)
- **Third-party workarounds:** Users have built tools to bridge the gap, including a script that applies the Dropbox ignore attribute from git's ignore rules, and the "dropignore" tool. This is evidence of unmet demand for pattern-based ignores. — [GitHub gist](https://gist.github.com/coder0xff/ca41728fd55b0f74dd970ff46972cdbb); [mweirauch/dropignore](https://github.com/mweirauch/dropignore)
- **Dropbox patent:** A 2025 US patent (US 12,306,799 B2) describes writing an "ignored" flag as an extended attribute based on rules in an ignore file. This suggests Dropbox has at least explored rule files. It is not evidence of a shipped feature. — [USPTO Gazette](https://patentsgazette.uspto.gov/week20/OG/html/1534-3/US12306799-20250520.html)
- **Dropbox on File Provider:** Files not explicitly marked "available offline" are automatically made online-only when disk space is low. Only files marked available offline count as occupying disk space. — [Dropbox Help: Expected changes with Dropbox on File Provider](https://help.dropbox.com/installs/macos-support-for-expected-changes) (via search snippet)
- **OneDrive Files On-Demand:** Files marked "Always keep on this device" show a green circle with a white check. They are always downloaded and available offline. — [Microsoft Support: Files On-Demand for Windows](https://support.microsoft.com/onedrive/save-disk-space-with-onedrive-files-on-demand-for-windows)
- **OneDrive deletion semantics:** Deleting an online-only file on the device deletes it from OneDrive on all devices and online. A deleted locally available file also goes to the device recycle bin. — [Microsoft Support](https://support.microsoft.com/onedrive/save-disk-space-with-onedrive-files-on-demand-for-windows)
- **OneDrive and Storage Sense:** Files marked "Always keep on this device" cannot be removed by Storage Sense. This is a community answer, not official documentation. — [Microsoft Q&A](https://learn.microsoft.com/en-us/answers/a/12694166)
- **Google Drive modes:** Drive for desktop has two modes. Mirror downloads a full local copy that is offline by default. Stream keeps files in the cloud and downloads them on demand. Google warns that deleting the old Mirror folder before all changes upload loses the un-synced files when switching modes. — [Google Drive Help: Stream & mirror files](https://support.google.com/drive/answer/13401938?hl=en)
- **Sync.com:** Offers selective sync (choose folders) through the desktop app. Its "CloudFiles" setting keeps files cloud-only until opened. Sync is file-level, not block-level, so a partial change to a large file re-uploads the whole file. There is no Linux desktop app, only an early-access WebDAV option. — [Cloudwards: Sync.com vs pCloud](https://www.cloudwards.net/sync-com-vs-pcloud/); [Gizmodo: Sync.com review](https://gizmodo.com/best-cloud-storage/sync)
- **Tresorit:** Offers selective sync in its desktop app and documents "Advanced sync filters" for exclusions. — [Cloudwards: Sync.com vs Tresorit](https://www.cloudwards.net/sync-com-vs-tresorit/); [Tresorit Support: Advanced sync filters](https://support.tresorit.com/hc/en-us/articles/217103697-Advanced-sync-filters)
- **pCloud:** Built around a virtual drive (pCloud Drive), with selective sync folders on desktop. TechRadar warns that files deleted in pCloud are also deleted from their primary location on the computer, and vice versa. — [TechRadar: pCloud review](https://www.techradar.com/reviews/pcloud); [Gizmodo: pCloud vs Sync](https://gizmodo.com/best-cloud-storage/pcloud-vs-sync)
- **Proton Drive:** Users have filed a long-standing feature request for selective sync (folder selection) in desktop clients. A reviewer says the desktop app does not function as a virtual drive and cannot view, open, or edit synced files. — [Proton UserVoice: Selective syncing](https://protonmail.uservoice.com/forums/932839-proton-drive/suggestions/45727027-selective-syncing-of-files-for-mac-linux-windows); [Cloudwards: Proton Drive review](https://www.cloudwards.net/review/proton-drive/)
- **Syncthing `.stignore`:** A plain-text pattern list relative to the folder root that supports wildcards, ranges, alternatives, `!` negation, and a `(?d)` prefix that allows deleting ignored files that would otherwise block directory removal. The first matching pattern wins. The file only applies at the folder root. — [Syncthing Docs: Ignoring Files](https://docs.syncthing.net/users/ignoring)
- **Syncthing vs Resilio selective sync:** A forum user notes that Syncthing requires writing patterns without seeing the remote file list. Resilio's selective sync lets you browse remote contents and choose in the UI. The user returned to Resilio for syncing a scattered subset of files. — [Syncthing Forum: Selective sync selection](https://forum.syncthing.net/t/selective-sync-selection/14210)
- **Resilio:** Has an ignore list (`IgnoreList` / `.sync` metadata). Community ignore lists for running both tools exclude `.sync`, `.syncID`, `.syncIgnore`, `.syncArchive`, `*.syncPart`, and so on. — [Resilio Help: Ignoring files in Sync Ignore List](https://help.resilio.com/hc/en-us/articles/205458165-Ignoring-files-in-Sync-Ignore-List); [Syncthing Forum: Useful .stignore Patterns](https://forum.syncthing.net/t/useful-stignore-patterns/1175/85)
- **Mutagen (developer sync tool):** Uses ignore syntax "almost identical to Git's (with a few helpful extensions)". This is an example of developer-grade exclusion UX. — [Mutagen Docs: Ignores](https://mutagen.io/documentation/synchronization/ignores/)

### Inferences
- There is a clear gap between consumer products (placeholders and pinning, but no pattern exclusions) and developer/P2P tools (powerful patterns, but no visual browsing of remote content). Nobody combines visual remote-tree selection, gitignore-style rules, and per-device profiles stored server-side.
- Dropbox's xattr approach is per-device and invisible. That makes it error-prone for anyone with `node_modules`, build artifacts, or virtualenvs inside synced folders, which is a common developer complaint, and the gist/dropignore workarounds show it.
- Per-device selective sync exists implicitly in most clients, because selection is set locally. None of the sources describe a central dashboard to see or edit what each device syncs.

### Gaps
- **Maestral `.mignore`:** No source returned Maestral docs. My understanding (unverified in this session) is that Maestral, an open-source Dropbox client, supports a `.mignore` file with gitignore-style syntax at the Dropbox folder root, plus selective sync of folders. Verify at maestral.app/docs before citing.
- **Box (personal) / Box Drive:** No sources retrieved on its selective sync, offline marking, or exclusions.
- **Filen, MEGA, Nextcloud, Seafile:** No retrieved sources on placeholder support or exclusion rules. From background knowledge (unverified): Nextcloud has virtual files on Windows/macOS and an "ignored files" pattern editor, Seafile has SeaDrive (virtual drive) and `seafile-ignore.txt`, and MEGA has `.megaignore`. These need verification.
- No current source confirmed whether Google Drive for desktop supports any exclusion patterns. I believe it does not, but that is unverified.

## macOS File Provider transition (~/Library/CloudStorage): limitations and complaints

### Takeaway
Apple's File Provider framework forced Dropbox, Google Drive, and OneDrive to move their sync roots into `~/Library/CloudStorage`. Users lost free choice of folder location. External-drive support was removed and later only partly restored by Dropbox (APFS-formatted drives, macOS 15.4+, under 500k files), and Google lets macOS control cache location and size. These changes caused a sustained backlash, especially from users with large libraries on external disks.

### Cited Findings
- **Dropbox:** The Dropbox folder moves to `~/Library/CloudStorage` on the File Provider version, and showing Dropbox in the Finder toolbar isn't supported. — [Dropbox Help: Expected changes with Dropbox on File Provider](https://help.dropbox.com/installs/macos-support-for-expected-changes)
- **Dropbox external drives:** External drives are supported only if they meet specific format requirements. The help page explains converting a drive to APFS and encrypting it, and beta participants must first format their drive. — [Dropbox Help: External drive support for Dropbox on File Provider](https://help.dropbox.com/installs/mac-external-drive-support)
- **Dropbox external drive requirements:** Moving the Dropbox folder to an external drive requires macOS 15.4+, fewer than 500,000 files in the Dropbox folder on the device, and an APFS-formatted drive. This comes from a secondary source (a university IT page). — [U. Michigan TeamDynamix: Dropbox File Provider on macOS](https://teamdynamix.umich.edu/TDClient/30/Portal/KB/Article/13897/Dropbox-File-Provider-on-macOS-Computers)
- **Original backlash (2023):** Coverage said the change left users who keep their Dropbox folder on an external drive without that option. A Dropbox forum thread was titled "Disaster: Dropbox removing external disk support for Mac users". — [9to5Mac, Feb 2023](https://9to5mac.com/2023/02/14/dropbox-macos-external-drives/); [Dropbox Forum thread](https://www.dropboxforum.com/discussions/101001016/dropbox-removing-external-disk-support-for-mac-users/659876/replies/693051)
- **Later coverage:** An iClarified piece dated December 2025 is headlined "Dropbox will no longer support external drives on Mac". Its content was not retrieved, so its exact claims, and whether they conflict with the beta APFS support above, are unverified. — [iClarified](https://www.iclarified.com/89295/dropbox-will-no-longer-support-external-drives-on-mac)
- **Google Drive for desktop on macOS:** Uses File Provider on macOS 12.1+. If settings say "Folder location is controlled by macOS", File Provider is active. You can't set the streaming cache to an external drive. macOS manages the content cache, so you can't set a size limit. Files that haven't been downloaded aren't accessible. The cache supports APFS/HFS+, not network volumes (SMB/NFS). — [Google Drive Help: Use Drive for desktop on macOS](https://support.google.com/drive/answer/12178485?hl=en)
- **Google Drive external drives:** Syncing or backing up an external drive requires granting it permission. — [Google Drive Help](https://support.google.com/drive/answer/12178485?hl=en)
- **Google Drive loading loop:** User reports describe Drive for desktop on macOS stuck at "Loading your Files" after reinstalling, with deleting DriveFS and restarting not helping. — [Apple Community thread](https://discussions.apple.com/thread/255233440)
- **Desire to sync to external disk:** An Apple Community thread asks how to sync the Google Drive folder to an external disk. This is evidence the limitation is felt. — [Apple Community](https://discussions.apple.com/thread/255578547)

### Inferences
- The File Provider move turned folder location, cache size, and eviction policy from user choices into OS choices. Users with small internal SSDs and large libraries on external or NAS storage are the most underserved, especially given the "no network volumes" and "APFS only" restrictions.
- Automatic eviction under low disk space (Dropbox) makes local availability non-deterministic unless files are explicitly pinned. That is a transparency problem: users can't easily predict what will be on disk offline.

### Gaps
- **OneDrive on macOS:** OneDrive also runs on File Provider, and Files On-Demand is reportedly mandatory with no "disable" option on modern macOS. No source was retrieved to confirm this in this session; Microsoft's Mac Files On-Demand page is listed in results but not fetched ([Microsoft Support: Files On-Demand for Mac](https://support.microsoft.com/office/save-disk-space-with-onedrive-files-on-demand-for-mac-529f6d53-e572-4922-a585-e7a318c135f0)).
- No quantitative data on File Provider performance (indexing time, CPU usage) was found. Complaints about Spotlight indexing, app compatibility with paths, and symlink breakage under File Provider are plausible but were not sourced here.
- Whether pCloud, Proton Drive, Sync.com, or MEGA use File Provider on macOS was not established.

## Sync status transparency: queues, errors, conflicts, activity logs

### Takeaway
Official docs say little about per-file queues or error reasons. User complaints focus on opaque "stuck syncing" states (Google Drive), unexplained conflicts and phantom deletions (Proton Drive, pCloud), and support responses that amount to "reinstall". Opaque status is a recurring theme across products.

### Cited Findings
- **Google Drive, official troubleshooting:** The suggested first steps are basic: check the internet connection and restart Drive for desktop. — [Google Drive Help: Manage Drive for desktop advanced guide](https://support.google.com/drive/answer/16631477?hl=en)
- **Google Drive, stuck states:** A third-party guide says a stuck state looks like files stuck uploading, edits that never reach other devices, or a vanished G: drive. Its advice is to pause and resume, then quit the app. Low disk space hits Mirror-mode users hardest. — [HelpDeskGeek: Google Drive for Desktop not syncing on Windows 11](https://helpdeskgeek.com/google-drive-for-desktop-not-syncing-windows-11/)
- **Google Drive, Stream mode and symlinks:** Stream mode broke symlinks to system folders because the G: drive appears only after the app starts. Mirror mode worked. — [GitHub issue, AssistantComputerControl #94](https://www.github.com/AlbertMN/AssistantComputerControl/issues/94)
- **Google Drive activity:** Google's "Check activity & file versions" page provides an activity panel for files. — [Google Drive Help](https://support.google.com/drive/answer/2409045?hl=en)
- **Proton Drive:** Trustpilot reviewers describe near-daily sync issues, files shown as synced on one laptop but deleted on another, "file conflicts all over the place", slow transfers, and a sync client that corrupted files and was hard to uninstall. Proton's replies typically point to support. Some reviewers report no problems. These reviews are unverified and anecdotal. — [Trustpilot: Proton Drive](https://trustpilot.com/review/proton.me/drive)
- **pCloud:** A G2 reviewer reported losing about 800 GB of data. Another stopped syncing and uploads manually every few months. A TrustRadius reviewer said "Synchronization on macOS is flawed". Support advised one Trustpilot user to stop sync, uninstall and reinstall the Mac app, and restart sync. — [G2: pCloud reviews](https://g2.com/products/pcloud/reviews?page=3); [TrustRadius: pCloud](https://www.trustradius.com/reviews/pcloud-2025-10-07-14-10-19); [Trustpilot: pCloud](https://www.trustpilot.com/review/pcloud.com?page=4)
- **Dropbox on iOS:** Users report that camera upload stops unless the upload screen is in view, which is an example of opaque mobile sync state. — [Dropbox Forum: No iPhone background photo upload](https://www.dropboxforum.com/discussions/101001014/no-iphone-background-photo-upload/573056)

### Inferences
- "Reinstall or reset" as a standard support answer, seen with pCloud and Google Drive, signals that clients don't expose enough state (queue, per-file error reason, last successful sync) for users to diagnose problems themselves.
- Phantom deletions and conflicts, such as Proton's "synced on one device but deleted on another", show demand for an auditable, human-readable sync log that says which device did what and why.

### Gaps
- No source was retrieved that documents per-file sync queues or error-reason UIs in Dropbox, OneDrive, or Google Drive. From background knowledge (unverified): Dropbox shows a "syncing N files" list with "can't sync" reasons in its tray UI, OneDrive shows "View sync problems", and Syncthing's web UI shows per-folder out-of-sync items and failed items with errors. These need sourcing.
- Conflict-copy naming conventions (for example, Dropbox's "conflicted copy" and Syncthing's `.sync-conflict-*`) are not sourced here.

## Version history and deleted-file recovery windows

### Takeaway
Retention ranges from 30 days (Dropbox Basic/Plus, OneDrive personal, Google Drive non-native files) to 180 days or a year on higher tiers (Dropbox Professional/Advanced, pCloud paid add-ons, Sync.com and Tresorit higher plans). Google Drive also caps non-native file versions at 100.

### Cited Findings
- **Dropbox:** Basic and Plus have 30-day version history. Professional and Standard have 180 days. Advanced has one year. These figures come from 2026 third-party pricing guides; the official plans page was truncated and could not be confirmed. — [Internxt: Dropbox pricing 2026](https://blog.internxt.com/dropbox-pricing/); [AllAboutCookies: Dropbox pricing 2026](https://allaboutcookies.org/dropbox-pricing)
- **Google Drive (non-native files):** A version may be permanently deleted after 30 days or once there are 100 newer versions. "Keep forever" exempts a version from that cleanup. Docs/Sheets/Slides version history works differently. — [Google Drive Help: Check activity & file versions](https://support.google.com/drive/answer/2409045?hl=en)
- **Google Drive Trash:** Drive deletes trashed files 30 days after they're moved there by default. Workspace admins can recover files deleted from trash for up to 25 days. — [Google Vault Help](https://support.google.com/vault/answer/7657465?hl%253Den); [U. Michigan ITS](https://its.umich.edu/communication/collaboration/google/update/google-drive-will-automatically-delete-trash-after-30-days)
- **OneDrive personal:** The recycle bin keeps items for up to 30 days for Microsoft accounts, versus 93 days for work/school accounts. Files Restore lets users roll back to any point in the past 30 days. — [Microsoft Support](https://support.microsoft.com/onedrive/save-disk-space-with-onedrive-files-on-demand-for-windows); [Microsoft Learn: OneDrive overview](https://learn.microsoft.com/en-us/sharepoint/onedrive-overview)
- **pCloud:** One source cites 180-day history on Plus and 1-year on Professional. Another says extended file history costs extra even on paid personal plans. The sources conflict. — [Cloudwards: pCloud vs MEGA](https://cloudwards.net/pcloud-vs-mega/); [Gizmodo: MEGA vs pCloud](https://gizmodo.com/best-cloud-storage/mega-vs-pcloud)
- **Sync.com:** Markets 365-day version history as ransomware protection, but one source says 365 days applies only on higher plans. — [Cloudwards: Sync.com vs pCloud](https://www.cloudwards.net/sync-com-vs-pcloud/); [Gizmodo: pCloud vs Sync](https://gizmodo.com/best-cloud-storage/pcloud-vs-sync)
- **Tresorit:** Business tiers reportedly have 365-day history. — [Cloudwards: Sync.com vs Tresorit](https://www.cloudwards.net/sync-com-vs-tresorit/)
- **SharePoint/OneDrive version-count limits:** Microsoft documents configurable version limits for document libraries and OneDrive (mainly for business). — [Microsoft Learn: Version history limits](https://learn.microsoft.com/en-us/sharepoint/document-library-version-history-limits)

### Inferences
- The consumer-tier default is about 30 days across the big three. Longer retention is a paid differentiator. The privacy-focused players (Sync.com, Tresorit) use longer history as a selling point.
- Google's 100-version cap means frequently saved binary files, such as databases or project files, can lose useful history well before 30 days, and users are unlikely to know this.

### Gaps
- No verified figures were found for Proton Drive, MEGA, Filen, Box personal, Nextcloud, or Seafile retention.
- No confirmed OneDrive personal per-file version count limit. A 25-version figure circulates but was not confirmed.
- The mediaatelier.com cloud comparison of version history could not be fetched (network block).

## Mobile capabilities: background upload and offline folders

### Takeaway
On iOS, background upload is constrained by Apple: apps get only OS-granted background time. Dropbox and Proton both tell users to open the app often. Camera-upload stalls are a long-running complaint. Offline-folder support on mobile was not well documented in the sources retrieved.

### Cited Findings
- **iOS background time:** Dropbox says no non-Apple app can run indefinitely in the background on iOS. The app must request background time, isn't notified of new photos, and must wait for iOS to grant time. — [Dropbox Help: Why aren't my photos uploading in the background?](https://help.dropbox.com/create-upload/upload-not-working-in-background)
- **Dropbox's current approach:** Dropbox stopped using location services for background time and relies on Background App Refresh. It recommends opening the app often and using overnight uploads for large batches. — [Dropbox Help](https://help.dropbox.com/create-upload/upload-not-working-in-background)
- **Proton Drive:** Opening the iOS app regularly raises iOS's priority for its background tasks. — [Proton Support: iOS background uploads](https://proton.me/support/drive-ios-background-uploads)
- **User reports:** Dropbox camera uploads stop unless the upload screen is in view (2021-22 threads). — [Dropbox Forum](https://www.dropboxforum.com/discussions/101001014/no-iphone-background-photo-upload/573056)
- **Nextcloud:** A forum user said Google Photos and Amazon Photos upload in the background on iOS without issue, while the Nextcloud app does not. This is an anecdote. — [Nextcloud Forum](https://help.nextcloud.com/t/new-nextcloud-ios-app-background-uploading-not-working/13452/33)

### Inferences
- Mobile sync transparency is weak. Users can't tell whether an upload is pending because of OS scheduling or an error, and a pending-upload count with an "iOS hasn't granted background time since X" explanation would address this directly.

### Gaps
- Android background upload behavior and offline-folder support (Dropbox "offline folders" on paid plans, OneDrive "make available offline", and so on) were not sourced in this session.
- No current source covers Google Photos/Drive or OneDrive iOS background upload mechanics.

## Recurring complaints by product

### Takeaway
Each vendor has a signature complaint. Dropbox: monetization (3-device limit, price rises) and the macOS File Provider and external-drive change. OneDrive: silently enabled Folder Backup (Known Folder Move) on Windows 11. Google Drive: stuck or opaque sync and mode-switch risk. Proton Drive: immature desktop sync, no official Linux GUI until a 2026 CLI. pCloud: macOS sync reliability. Sync.com: no Linux client and file-level sync. Syncthing: no visual selective sync.

### Cited Findings
- **Dropbox, device limit:** Since March 2019, free Basic accounts are limited to three linked devices; paid plans have unlimited devices. Critics called it a nudge toward paid plans aimed at power users, and Windows Report cited Reddit users switching to OneDrive. — [Engadget](https://www.engadget.com/2019/03/14/dropbox-basic-three-device-limit/); [TidBITS](https://tidbits.com/2019/03/14/dropbox-limits-free-accounts-to-three-devices/); [Windows Report](https://windowsreport.com/?p=386483)
- **Dropbox, pricing:** ITPro reported 20% price rises, with the cheapest plan just under 100 a year. The article's date is unknown. Users on Dropbox forums have long asked for plans smaller than 1-2 TB. 2026 guides list Plus at about $9.99/month annually or $11.99 monthly for 2 TB. — [ITPro: Is it time to drop Dropbox?](https://itpro.com/cloud/33995/is-it-time-to-drop-dropbox); [Dropbox Forum: plans smaller than 1 TB](https://www.dropboxforum.com/t5/Dropbox/Can-we-have-plans-that-are-smaller-than-1-TB/idc-p/342937); [AllAboutCookies](https://allaboutcookies.org/dropbox-pricing)
- **OneDrive, Folder Backup (KFM):** Windows 11 auto-enables OneDrive Folder Backup without telling users. Clean installs of 25H2 reportedly move Desktop/Documents/Pictures to OneDrive automatically, and 25H2 no longer prompts. When auto-enabled, it commingles local folder contents with the OneDrive folders, so reversing it requires choosing where content lives. — [Thurrott: De-Enshittify Windows 11: OneDrive](https://www.thurrott.com/windows/windows-11/332529/de-enshittify-windows-11-onedrive); [Office Watch 2026: Why did Windows move my files to OneDrive?](https://office-watch.com/2026/why-have-my-files-moved-to-onedrive/); [Microsoft Tech Community thread](https://techcommunity.microsoft.com/discussions/windows11/warning-new-win11-pc-onedrive-problem/4462921)
- **OneDrive, reassurance:** Windows Central says Microsoft isn't deleting files. The confusion stems from sync semantics, where local copies still exist after redirection. — [Windows Central](https://www.windowscentral.com/software-apps/microsoft-isnt-deleting-your-windows-11-files-onedrive-sync-confusion)
- **Google Drive:** Stuck uploading or "Loading your files" loops, a G: drive vanishing, and data-loss risk when switching Mirror to Stream before uploads complete. — [HelpDeskGeek](https://helpdeskgeek.com/google-drive-for-desktop-not-syncing-windows-11/); [Apple Community](https://discussions.apple.com/thread/255233440); [Google Help](https://support.google.com/drive/answer/13401938?hl=en)
- **Proton Drive, maturity:** There is no official Linux desktop client yet. A native client is in development with a target of shipping before year-end 2026, and an official CLI arrived in June 2026. Users complain about sync reliability, a desktop app that isn't a virtual drive, and missing selective sync. A 2026 review says an infrastructure update fixed speed problems, but desktop file management still lags Google Drive. — [Linuxiac](https://linuxiac.com/proton-drive-native-linux-client-is-finally-in-development/); [OMG! Ubuntu, June 2026](https://www.omgubuntu.co.uk/2026/06/proton-drive-linux-client); [It's FOSS](https://itsfoss.com/news/proton-drive-docs-update/); [GadgetReview](https://www.gadgetreview.com/proton-drive-review-a-vault-built-for-people-who-dont-trust-the-cloud); [Trustpilot](https://trustpilot.com/review/proton.me/drive)
- **Proton Drive, Linux status conflict:** Sources disagree. One guide claims Windows/macOS/Linux desktop sync exists, while the others say Linux has no official GUI. A StarryHope article titled "Proton Drive Just Came to Linux" (2026) may refer to the CLI or a beta; its content was not verified. — [StarryHope](https://www.starryhope.com/linux/proton-drive-linux-cloud-storage-2026/)
- **pCloud:** macOS sync described as flawed, a reported large data loss, and reinstall-based support. Positive reviewers praise the virtual drive's stability. — [TrustRadius](https://www.trustradius.com/reviews/pcloud-2025-10-07-14-10-19); [G2](https://g2.com/products/pcloud/reviews?page=3)
- **Sync.com:** No Linux app and file-level (not block-level) sync. Capterra averages 4.1/5 across 57 reviews, with mostly minor complaints. — [Gizmodo](https://gizmodo.com/best-cloud-storage/sync); [Capterra](https://www.capterra.com/p/161061/Sync-com/reviews/)
- **Syncthing:** Selective sync by blind pattern-writing, with no remote browse UI. — [Syncthing Forum](https://forum.syncthing.net/t/selective-sync-selection/14210)

### Inferences
- **Opportunity themes:**
  1. Deterministic, user-controlled local placement, including external, NAS, and APFS-agnostic storage, within or around File Provider limits.
  2. Visual remote-tree selective sync combined with gitignore-style rules that sync across devices.
  3. A transparent per-file queue and log with reasons and device attribution.
  4. No dark patterns, meaning no silent folder redirection like OneDrive's KFM.
  5. Fair device and pricing policies.
- The privacy-first players (Proton, Sync.com, pCloud, Filen) compete on encryption but trail on sync-client maturity and control features. That leaves room for a product that matches mainstream sync UX with power-user control.

### Gaps
- **Box (personal):** No complaint data was retrieved. From background knowledge (unverified): the free personal plan has a 250 MB upload size limit and no version history, and Box Drive is primarily a streaming client.
- **Filen and MEGA:** No sync-specific complaint data was retrieved.
- **Nextcloud and Seafile:** Self-hosted complaints (for example, Nextcloud client conflicts and performance) were not sourced.
- **Maestral:** Status as of 2026 (maintenance, File Provider compatibility) is unknown.
- **Reddit and HN threads:** These could not be retrieved directly. Complaint frequency here relies on review sites and vendor forums, which are anecdotal.
