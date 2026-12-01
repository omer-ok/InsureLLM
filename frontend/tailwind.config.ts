import type { Config } from "tailwindcss";
import typography from "@tailwindcss/typography";

export default {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: { extend: { colors: { ink: "#202a36", blue: { 50: "#eef5ff", 100: "#dceafe", 500: "#326ce5", 600: "#275dd3", 700: "#204cae" } }, fontFamily: { sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"] } } },
  plugins: [typography],
} satisfies Config;
