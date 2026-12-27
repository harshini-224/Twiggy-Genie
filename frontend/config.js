// Set API_BASE_URL to the Render backend origin before deploying the Static Site.
// Example: https://<your-render-backend>.onrender.com
window.TWIGGY_API_BASE = "https://twiggy-genie-api-j3gv.onrender.com";
window.TWIGGY_CONFIG = Object.assign(
    { API_BASE_URL: window.TWIGGY_API_BASE },
    window.TWIGGY_CONFIG || {}
);
