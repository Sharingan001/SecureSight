# Roadmap to production

Each phase has a gate. Do not start relying on the next phase until the gate is met.

## Phase 1: Installs and runs reliably
- [x] Database upgrades run automatically and match the code
- [x] Docker setup works without the withdrawn MinIO image, with or without a GPU
- [x] Hourly cleanup runs, and never deletes the only copy of evidence
- [x] Reports and heatmaps are fetched back from storage after cleanup
- [x] A readiness check for uptime monitors
- [x] The app only says "saved" once the database has saved
- [x] Tests, migrations and the Docker stack are checked on every push, with a real photo sent through
- [x] The worker starts on a fresh install (its Redis packages did not match), and every package version is locked
- [x] No claims in the README or reports that testing does not support

**Gate:** CI is green, and one real photo and one real video go through on the actual server.

## Phase 2: Faster, fixed and more useful
Faster
- [x] One AI model instead of three, with the same scores: less memory, a smaller download
- [x] The app stays fast while Redis is down

Fixed
- [x] Analyses left "processing" by a crash are marked as failed and can be uploaded again
- [x] Two uploads can no longer get the same evidence ID and overwrite each other
- [x] Progress shows what the server is really doing
- [x] Videos play in the evidence viewer
- [x] The menu is available on phones
- [x] Nothing of the previous user stays on screen after signing out

New
- [x] Upload several files at once
- [x] Cases screen: create a case, add evidence and notes, change its status
- [x] Search, filter and page through the history
- [x] Delete an analysis from the results screen
- [x] The results screen says which detectors could not run, and that a low score is no proof

Redesigned
- [x] One page per analysis with the evidence, the verdict and the reasons for it side by side; light, dark and phone
- [x] Pages have their own address, so Back, refresh and links work. An upload carries on when the page is closed
- [x] No fonts or scripts from other websites, so it also works on a closed network
- [x] Reviewers can find everyone's work, and a closed case is locked
- [x] The examiner signs their own conclusion next to the app's verdict, in the report and the chain of custody
- [x] The PDF report shows the file's metadata and when it was received. Before, it always said there was no metadata
- [ ] The PDF report explains the verdict like the results page does, and prints names and reasons in any script

**Gate:** two or three real users finish an investigation, from upload to case, without help.

## Phase 3: Safe to give to users
- [x] Admin screen to add, disable and change the role of users, and to reset a sign-in
- [x] A command that makes the first admin, and a setting that closes public registration
- [x] Change your password, which signs out every other device
- [x] Two-factor sign-in screen. An unfinished setup no longer locks you out
- [ ] HTTPS in front of the app *(needs a domain and a server)*
- [ ] Daily backups of the database and evidence, with a tested restore
- [ ] Alerts for errors, a stuck queue and a full disk
- [ ] Rate limits per user instead of per IP address
- [ ] Pin the exact version of each downloaded AI model; scan dependencies for known holes

**Gate:** a restore from backup works on an empty server, and a stopped worker raises an alert.

## Phase 4: Catches the fakes that matter
Today: 75% of fakes caught, 77% of face swaps, 4% of real photos called fake (376 images). Before the
face-swap detector: 37%, 3% and 3%. At WhatsApp quality: 63%, 73% and 1%.
Videos: 73% of face swaps caught, 1 of 41 real videos called fake (82 videos not used to set the limits).
- [ ] A locked test set, never used for training: phone photos, recent generators, face swaps, real deepfake videos
- [x] A face-swap detector trained only on photos whose terms allow commercial use
- [x] Test it on swaps from a second tool, and on face-swap videos
- [ ] Detect videos that are entirely AI-generated; the main detector is not reliable on videos
- [ ] Measure audio and lip-sync detection, which has never been done
- [ ] CI fails if accuracy drops

**Gate (proposed):** at least 80% of face swaps and 80% of all fakes caught, with at most 2% of real photos called fake.

## Phase 5: Checked by other people
- [ ] Licence file, and a check of the licences of the models and training data
- [ ] Privacy notice, retention period and legal basis for processing faces *(needs a lawyer)*
- [ ] Outside security test
- [ ] Load test at the expected number of users
- [ ] Pilot with a few real examiners, comparing their conclusions with the app's

**Gate:** no serious security finding is open, and the pilot users would use it again.

## Phase 6: Launch
- [ ] Staging server that matches production, and a written way to roll back
- [ ] Someone is responsible for alerts, updates and support
- [ ] Accuracy is measured again every quarter against new generators
