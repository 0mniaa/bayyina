/** @type {import('next').NextConfig} */
const API_ORIGIN = process.env.NEXT_API_ORIGIN ?? "http://127.0.0.1:8000";

const nextConfig = {
  // The browser talks to the Next server only. /api/* is a route handler that also adds the
  // API key server-side; /health is a plain rewrite.
  // Same origin, so no CORS configuration is needed for the UI and no API key is exposed.
  async rewrites() {
    return [
      { source: "/health/:path*", destination: `${API_ORIGIN}/health/:path*` },
    ];
  },
};
export default nextConfig;
