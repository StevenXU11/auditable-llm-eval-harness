# Security

Do not commit `.env`, `.env.local`, API keys, private datasets, or generated Run artifacts containing sensitive input.

The default provider endpoint is restricted to HTTPS. Credential-bearing requests reject redirects and validate resolved network addresses before connecting. For responsible disclosure, open a private security advisory in this repository instead of publishing credential or dataset samples in a public issue.
