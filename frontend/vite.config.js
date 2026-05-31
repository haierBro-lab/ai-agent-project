import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
// Vite 配置
// - dev server 监听 5173（与后端 8000 分开）
// - /api 和 / 的请求反向代理到后端，避免 CORS 调试麻烦
// - SSE（/api/tasks/{id}/stream）通过同一个代理走，ws: false 即可（SSE 是 HTTP 长连接）
export default defineConfig({
    plugins: [react()],
    server: {
        port: 5173,
        proxy: {
            "/api": {
                target: "http://localhost:8000",
                changeOrigin: true,
            },
        },
    },
    build: {
        outDir: "dist",
        sourcemap: true,
    },
});
