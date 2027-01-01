# 0024 Source releases

Requirements REL-001/004/008/011/013/016 and OBS-009.

After independent review, required checks and publication authorization,
create an annotated SemVer tag on the checked commit on `main`. Use a
GitHub Release in the official repository for notes and GitHub's generated
source archives. A Git clone of the tag is the documented way to build.
Since 0.7.1 the generated archives build, too. They carry the commit in `swift/commit.txt`. We do not test them for every release. Protect `main` and release
tags where supported. Enable immutable releases where available. A published tag is never moved or reused.

The official repository, its access controls and the protected tag establish
the publisher and version. Record the full commit ID and passing CI run in
the release record. Users can match the checkout to that commit, verify the
locked inputs and check the local build's commit and hashes. Build identity
describes the local build.

Users update by building another tag and selecting its CLI path. Shipping
binaries would require a separate decision and a publisher authentication
design covering trust bootstrap, signing and key custody, rotation and
revocation, integrity, platform distribution, and update and recovery policy.
