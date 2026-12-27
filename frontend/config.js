// Set API_BASE_URL to the Render backend origin before deploying the Static Site.
// Example: https://<your-render-backend>.onrender.com
window.TWIGGY_CONFIG = Object.assign(
    { API_BASE_URL: "http://127.0.0.1:8000" },
    window.TWIGGY_CONFIG || {}
);
