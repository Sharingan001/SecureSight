# Roadmap to production

Each phase has a gate. Do not start relying on the next phase until the gate is met.

## Phase 1: Installs and runs reliably
- [x] Database upgrades run automatically and match the code
- [x] Docker setup works without the withdrawn MinIO image, with or without a GPU
- [x] Hourly cleanup runs, and never deletes the only copy of evidence
- [x] Reports and heatmaps are fetched back from storage after cleanup
- [x] A readiness check for uptime monitors
- [x] The app only says "saved" once the database has saved
- [x] Tests, migrations and the Docker stack are checked on every push
- [x] No claims in the README or reports that testing does not support

**Gate:** CI is green, and one real photo and one real video go through on the actual server.

## Phase 2: Safe to give to users
- [ ] Admin screen to add, disable and change the role of users
- [ ] Two-factor sign-in screen (the API already supports it)
- [ ] HTTPS in front of the app *(needs a domain and a server)*
- [ ] Daily backups of the database and evidence, with a tested restore
- [ ] Alerts for errors, a stuck queue and a full disk
- [ ] Recover analyses left "processing" by a crash
- [ ] Stay fast while Redis is down (each signed-in request then waits about 4 seconds)
- [ ] Rate limits per user instead of per IP address
- [ ] Results screen warns when a detector could not run
- [ ] Pin the exact version of each downloaded AI model; scan dependencies for known holes

**Gate:** a restore from backup works on an empty server, and a stopped worker raises an alert.

## Phase 3: Catches the fakes that matter
Today: 37% of fakes caught, 3% of face swaps, 3% of real photos called fake (376 images).
- [ ] A locked test set, never used for training: phone photos, recent generators, face swaps, real deepfake videos
- [ ] Retrain on varied face swaps *(needs datasets whose terms allow the intended use)*
- [ ] Measure video and audio detection, which has never been done
- [ ] CI fails if accuracy drops

**Gate (proposed):** at least 80% of face swaps and 80% of all fakes caught, with at most 2% of real photos called fake.

## Phase 4: Checked by other people
- [ ] Licence file, and a check of the licences of the models and training data
- [ ] Privacy notice, retention period and legal basis for processing faces *(needs a lawyer)*
- [ ] Outside security test
- [ ] Load test at the expected number of users
- [ ] Pilot with a few real examiners, comparing their conclusions with the app's

**Gate:** no serious security finding is open, and the pilot users would use it again.

## Phase 5: Launch
- [ ] Staging server that matches production, and a written way to roll back
- [ ] Someone is responsible for alerts, updates and support
- [ ] Accuracy is measured again every quarter against new generators
