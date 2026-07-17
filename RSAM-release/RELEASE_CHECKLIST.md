# Release checklist

## Sensitive information

Run the following checks before every public release:

```bash
rg -n -i 'sk-[A-Za-z0-9]|api[_-]?key\s*=\s*["'"'][^"'"']+["'"']|/home/|/data[0-9]+/|@.+\.(com|edu|cn)' .
rg -n -i 'author|affiliation|acknowledg|orcid|email' .
```

Review every match manually. Environment-variable names and placeholder values
in `.env.example` are expected; real credentials and private endpoints are not.

## Files that must remain excluded

- Raw or processed social-media datasets
- Anchor caches and embedding caches
- Model checkpoints and serialized weights
- Logs and generated experiment outputs
- Populated `.env` files
- Private API endpoints and credentials
- Absolute local paths, usernames, names, affiliations, and email addresses

## Reproducibility

- Verify that `python -m compileall .` succeeds.
- Confirm that each command in `README.md` resolves relative paths correctly.
- Record Python, CUDA, and package versions used for the final release.
- Add the selected open-source license before publication.
