# Colab API (experimental, read-only)

The official beta API can list eligible runtime specs. An eligibility response
does not reserve a GPU or establish that unattended execution is free or
permitted. This workflow only reads eligibility: it does not start, stop,
schedule or connect to runtimes, access Drive, use paid resources, or bypass
usage restrictions. Kaggle and the existing interactive Colab notebook are
unchanged. Before adding execution we must validate policy, billing/quotas,
runtime connectivity, secure data access, and checkpoint persistence.

## One-time setup

1. Enable the [Colab API](https://console.cloud.google.com/apis/library/colaboratory.googleapis.com)
   in a dedicated VoxBridge Google Cloud project. Do not enable paid resources.
2. In [Google Auth Platform](https://console.cloud.google.com/auth/overview),
   configure branding and Audience (External/testing), add your Google account
   as a test user, and create a Desktop app OAuth client. In Data Access, use
   only `https://www.googleapis.com/auth/colaboratory.readonly`.
3. Download the OAuth desktop client JSON to your own computer (outside the repo).
   From a local checkout of this branch, on Windows PowerShell:

   ```powershell
   py -m pip install google-auth-oauthlib
   py scripts/colab_api_probe.py authorize --client "$HOME\Downloads\client_secret.json" --output "$HOME\Downloads\colab_oauth.json"
   ```

   Substitute the actual downloaded client filename. The browser consent
   uses a local loopback redirect. Only authorize the read-only Colab scope.
   The output file contains a refresh token: **never commit or share it**.
4. Add the complete contents of the generated `colab_oauth.json` as the
   repository Actions secret `COLAB_OAUTH_JSON` in
   [GitHub Settings](https://github.com/marcell93/VoxBridge/settings/secrets/actions).
   Remove local credential copies when they are no longer needed.
5. On PR #4, the repository owner can apply the `colab-probe` label once.
   This triggers the live read-only probe on the trusted research branch.
   After merge, the owner may also use workflow_dispatch.
   Ordinary PR tests run without secrets. The report logs only eligible
   resource types, not tokens or account identifiers.

Test-mode OAuth refresh tokens may expire after seven days. Reauthorize
if necessary; do not make the app public just to avoid testing expiration.
If the API rejects a token or doesn't return an explicitly read-only scope,
the probe fails closed. No runtime is created.

References:
- [Colab runtime specs list](https://developers.google.com/colab/api/reference/rest/v1beta/runtimespecs/list)
- [OAuth for desktop apps](https://developers.google.com/identity/protocols/oauth2/native-app)
- [Colab FAQ and limits](https://research.google.com/colaboratory/faq.html)
