# Security

SecureCoating-Vision is a research prototype. It is not a production-qualified control system.

## Reporting

Report suspected vulnerabilities privately to the repository owner through GitHub. Do not open a public issue for an unfixed security problem.

## Defaults

- The API defaults to fail-closed production mode.
- Development mode requires explicit environment overrides and must stay on a trusted workstation.
- The software E-stop is not a safety-rated plant E-stop.
- Do not connect this repository to physical industrial equipment without a separate safety review.

## Production minimum

```powershell
$env:SECURECOATING_ENV = "production"
$env:SECURECOATING_API_KEY = "<secret from your secret manager>"
$env:SECURECOATING_FACTORY_SECRET = "<certificate signing secret>"
$env:SECURECOATING_OPERATOR_CREDENTIALS = '[{"operator_id":"OP_SHIFT_A","token_sha256":"<sha256-of-operator-token>","roles":["operator","safety_reset"]}]'
$env:SECURECOATING_INDUSTRIAL_MOCK_MODE = "false"
```

Secrets must each contain at least 32 bytes. Do not store plaintext operator tokens in the repository.
