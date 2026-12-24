# Security Policy

## Supported Versions

Security fixes are applied to the latest release on the `main` branch.

| Version | Supported |
| --- | --- |
| `1.1.x` | Yes |
| `< 1.1.0` | No |

## Reporting a Vulnerability

If you discover a security issue (for example, parser crashes/DoS on untrusted CCSDS OEM/OCM/CDM files, XSS in the static web observatory, or supply-chain issues), please **do not** open a public GitHub issue with exploit details.

Instead, report it privately via [GitHub Security Advisories](https://github.com/ackerman23/OrbitGuard/security/advisories/new) on this repository. Include:

- A clear description of the issue and affected component (`src/orbitguard/` or `web/src/`)
- Minimal reproduction steps or a sanitized sample input
- Any suggested fix if you have one

I will acknowledge reports within 72 hours and coordinate a fix before public disclosure.

## Data & Operational Safety Boundaries

- **Client-local uploads:** Browser CDM and OEM inspection runs 100% locally in your browser with zero backend uploads.
- **No private data in issues/PRs:** Never attach restricted Space-Track CDMs, Special Perturbations ephemerides, or proprietary mission files to public GitHub issues or pull requests.
- **Non-operational software:** ORBITGUARD is a non-operational screening and analysis tool and must not be used as a sole safety-of-flight authority.
