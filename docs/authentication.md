# Accounts and authentication

Studio uses email/password accounts, including during local development. Open `/studio`, choose **Create an account**, and use a password of 12–128 characters. Signup signs you in immediately. Returning users sign in with their email and password. Email addresses are normalized and compared without case sensitivity.

The FastAPI service stores accounts in the existing workspace SQLite database. Passwords are hashed with Argon2id through `pwdlib`; plaintext passwords are never stored. Authentication is implemented locally and does not require an external identity provider.

## Sessions

Signup and login set the `ec_session` cookie to a signed, 12-hour JWT. The cookie is HttpOnly, SameSite=Strict, and Secure when the request uses HTTPS. Browser JavaScript does not receive the token in the JSON response or save it to local storage. Use HTTPS for hosted deployments.

JWT verification requires HS256, the expected issuer and audience, subject, session ID, issue time, and expiration. SQLite stores a hash of the session ID with its account and expiration. Each authenticated request checks that session record, so signing out immediately revokes a copied token as well as clearing the browser cookie. Existing sessions survive server restarts. Sessions expire after 12 hours; there is no refresh-token flow.

An optional `EASY_CLASSIFIERS_JWT_SECRET` configures the signing key and must contain at least 32 characters. Without it, the service generates a key and persists it in `workspace_settings`. Back up the database as sensitive application state. Changing the configured signing key invalidates tokens signed with the previous key.

Unsafe workspace requests with an Origin header must match the service's scheme and host. Signup, login, and administrator sign-in share a persistent limit of 30 attempts per client IP per five-minute window; malformed attempts count. A rejected attempt returns 429 and `Retry-After`. Proxy configuration must preserve the client address correctly for this limit to distinguish clients.

## Resource access and existing installations

Each new account owns the datasets it creates. Its classifier library only lists runs from those datasets. Dataset validation, training, previews, reports, predictions in Studio, exports, and classifier-key management check ownership on the server. Unknown resources and resources belonging to another account return 404. Keys created for shared example classifiers are also private to the creating account.

New accounts start with an empty classifier library. The credit/debit SMS demo and archived fish classifiers are not added to accounts or counted as their classifiers. Sample datasets and optional tutorials remain available in the Builder, and existing demo classifier IDs and API keys continue to work. The signed-in avatar uses initials from the email address; the public API reference shows a sign-in link for guests.

Existing datasets, runs, files, and classifier keys remain in place. They are not assigned to the first person who registers. To access historical data, configure `EASY_CLASSIFIERS_ADMIN_TOKEN` with a random value of at least 32 characters and choose **Administrator sign in**. The operator token grants access to all saved data, including account-owned resources; keep it private. It also remains usable as a bearer token for administration scripts. Rotating this operator token and restarting invalidates legacy administrator sessions, separately from account JWT sessions.

Accounts have application-level ownership checks within one deployment. The service still uses one shared SQLite database, filesystem, operator-controlled plan, inference process, and serial training worker. This does not provide separate customer deployments, organization roles, or isolated compute. Existing artifact formats and public prediction keys remain compatible.

## Workspace authentication API

| Method | Path | Behavior |
| --- | --- | --- |
| POST | `/api/auth/signup` | Accept JSON `{email, password}`; create an account and set its session cookie. Returns 201 with `{authenticated: true, user, admin: false}`. Duplicate accounts return 409. |
| POST | `/api/auth/login` | Accept JSON `{email, password}`; set a new session cookie. Invalid credentials return 401 with a generic error. |
| POST | `/api/auth/logout` | Revoke the current session and clear its cookie. Returns `{ok: true}`. |
| GET | `/api/auth/me` | Return `{user, admin}` for the current authenticated caller; guests receive 401. |
| GET | `/api/session` | Public session status, account identity, administrator status, and whether operator sign-in is configured. |
| POST | `/api/session` | Legacy administrator login with JSON `{token}`. Sets a revocable, opaque administrator session cookie. |
| DELETE | `/api/session` | Compatible logout endpoint for either session type. |

Authentication JSON bodies are limited to 4 KiB. Account responses contain only the account ID, normalized email, and creation timestamp. A server client can use a cookie jar, or send an account JWT as `Authorization: Bearer ...` on private workspace routes. An explicit Authorization header takes precedence over a browser cookie. FastAPI's combined OpenAPI schema and interactive documentation are available after signing in at `/api/openapi.json` and `/api/docs`.

The public `/v1/` prediction API continues to require separately generated classifier API keys. Neither an account JWT, a browser cookie, nor an operator token replaces a classifier key. See the [prediction API reference](api-reference.md).

## Current limits

Registration is open to anyone who can reach the service. Email addresses are not verified. Password reset, email delivery, password changes, social login, MFA, account deletion, and billing are not implemented. Protect the deployment appropriately for its intended audience; adding a login screen does not turn this shared training service into a fully provisioned SaaS platform.
