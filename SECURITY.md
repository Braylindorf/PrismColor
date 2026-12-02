# Security policy

PrismColor reads color profiles, lookup tables and HDR metadata that can come from anyone, so it treats every file as
untrusted. Sizes, offsets and table dimensions are checked before memory is reserved, and a malformed file throws an error.

A file that crashes PrismColor, makes it read out of bounds or makes it reserve far more memory than the file could
need is a security bug.

## Report a vulnerability

Use **Report a vulnerability** in this repository's **Security** tab. Please don't open a public issue. Include the
file or a way to make it, the call you made, and your macOS version.

Fixes go into the latest release.
