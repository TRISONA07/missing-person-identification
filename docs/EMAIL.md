# Email Notifications Setup

MPID Alert can email case owners when new pending facial matches are detected for their reported cases.

## 1. Environment Configuration (`.env`)

Copy `.env.example` to `.env` in the project root (`.env` is gitignored):

```env
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=your-address@gmail.com
SMTP_PASSWORD=your-16-char-app-password
MAIL_FROM=your-address@gmail.com
APP_BASE_URL=http://127.0.0.1:5000
NOTIFY_BATCH_SECONDS=45
NOTIFY_MAX_ATTEMPTS=3
```

Leave `SMTP_HOST` empty to run in console-only disabled mode: no real emails are sent, and the app logs `[email disabled] would email <address>: <subject>` to the console.

## 2. Gmail App Password Setup

1. Sign in to your Google Account and enable **2-Step Verification**.
2. Go to **Google Account -> Security -> App passwords**.
3. Create an App Password (e.g., named `MPID Alert`) and copy the 16-character password into `SMTP_PASSWORD`.
4. Set `SMTP_HOST=smtp.gmail.com`, `SMTP_PORT=587`, and `SMTP_USER` / `MAIL_FROM` to your Gmail address.

## 3. Testing Email Delivery

- **CLI command:**
  ```powershell
  .\venv\Scripts\python.exe -m flask --app run test-email you@example.com
  ```
- **Account page:** Log in, open **Account** in the sidebar, and click **Send me a test email** (rate-limited to once per 60 seconds).
- **Disabled mode:** Leave `SMTP_HOST` blank and run either method above to verify console output without sending real mail.

## 4. Privacy & Safety Design

Notification emails intentionally contain **only** the case name, the count of new possible matches, and a link to the Matches page. Emails **never** include:
- Case or sighting photographs / evidence images
- Locations or timestamps
- Sighting uploader names or contact details
- AI similarity scores
