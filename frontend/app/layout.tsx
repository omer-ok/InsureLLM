import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "InsureLLM | Knowledge Assistant",
  description: "Ask questions about InsureLLM, its people, and its products.",
};
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
