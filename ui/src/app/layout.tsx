import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MovieSeg | Phân tích khán giả và gợi ý phim trên MovieLens",
  description: "Gợi ý phim theo cụm người xem trên MovieLens 1M kết hợp phân khúc người dùng, luật kết hợp và Matrix Factorization.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="vi" suppressHydrationWarning>
      <body className="antialiased">
        {children}
      </body>
    </html>
  );
}
