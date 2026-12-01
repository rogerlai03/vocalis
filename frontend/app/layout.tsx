import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  metadataBase: new URL(process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000"),
  title: "Vocalis — AI Vocal Intelligence",
  description: "Turn an English song into an aligned vocal score with transparent technique analysis.",
  icons: { icon: "/favicon.svg", shortcut: "/favicon.svg" },
  openGraph: {
    title: "Vocalis — AI Vocal Intelligence",
    description: "Hear the performance. See the technique.",
    images: [{ url: "/og.png", width: 1732, height: 909, alt: "Vocalis AI vocal analysis" }],
  },
  twitter: {
    card: "summary_large_image",
    title: "Vocalis — AI Vocal Intelligence",
    description: "Hear the performance. See the technique.",
    images: ["/og.png"],
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className={`${geistSans.variable} ${geistMono.variable}`}>{children}</body>
    </html>
  );
}
