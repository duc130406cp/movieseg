"use client";

import { useState } from "react";

interface MoviePosterProps {
  title: string;
  genres: string;
  rank?: number;
  posterUrl?: string;
}

const GENRE_THEMES: Record<string, { bg: string; tag: string }> = {
  Action: { bg: "bg-slate-800", tag: "ACT" },
  "Sci-Fi": { bg: "bg-sky-900", tag: "SCI" },
  Adventure: { bg: "bg-teal-900", tag: "ADV" },
  Animation: { bg: "bg-amber-800", tag: "ANI" },
  "Children's": { bg: "bg-blue-800", tag: "FAM" },
  Comedy: { bg: "bg-orange-800", tag: "COM" },
  Crime: { bg: "bg-zinc-800", tag: "CRM" },
  Drama: { bg: "bg-slate-700", tag: "DRM" },
  Fantasy: { bg: "bg-indigo-900", tag: "FAN" },
  "Film-Noir": { bg: "bg-neutral-900", tag: "NOIR" },
  Horror: { bg: "bg-red-950", tag: "HOR" },
  Musical: { bg: "bg-rose-900", tag: "MUS" },
  Mystery: { bg: "bg-slate-900", tag: "MYS" },
  Romance: { bg: "bg-rose-800", tag: "ROM" },
  Thriller: { bg: "bg-zinc-900", tag: "THR" },
  War: { bg: "bg-stone-800", tag: "WAR" },
  Western: { bg: "bg-amber-900", tag: "WST" },
  Documentary: { bg: "bg-emerald-900", tag: "DOC" },
};

export function parseMovieTitle(rawTitle: string): { cleanTitle: string; year: string | null } {
  const yearMatch = rawTitle.match(/\((\d{4})\)\s*$/);
  const year = yearMatch ? yearMatch[1] : null;
  let base = yearMatch ? rawTitle.slice(0, yearMatch.index).trim() : rawTitle.trim();
  const parenMatch = base.match(/^(.*),\s*(The|A|An)\s*(\([^)]*\))$/i);
  if (parenMatch) {
    base = `${parenMatch[2]} ${parenMatch[1]} ${parenMatch[3]}`;
  } else {
    const articleMatch = base.match(/^(.*),\s*(The|A|An)$/i);
    if (articleMatch) {
      base = `${articleMatch[2]} ${articleMatch[1]}`;
    }
  }
  return { cleanTitle: base, year };
}

export function splitGenres(genres: string): string[] {
  return genres
    .split("|")
    .map((g) => g.trim())
    .filter(Boolean);
}

export function MoviePoster({ title, genres, rank, posterUrl }: MoviePosterProps) {
  const [imgFailed, setImgFailed] = useState(false);
  const genreList = splitGenres(genres);
  const primaryGenre = genreList[0] || "Drama";
  const theme = GENRE_THEMES[primaryGenre] || GENRE_THEMES.Drama;
  const { cleanTitle, year } = parseMovieTitle(title);

  const initials =
    cleanTitle
      .replace(/\([^)]*\)/g, " ")
      .replace(/[^A-Za-z0-9\s]/g, " ")
      .split(/\s+/)
      .filter((w) => w.length > 0 && !/^(the|a|an|of|and|in|to)$/i.test(w))
      .slice(0, 2)
      .map((w) => w[0].toUpperCase())
      .join("") || cleanTitle.replace(/[^A-Za-z0-9]/g, "").slice(0, 2).toUpperCase();

  const rankBadgeStyle =
    rank === 1
      ? "bg-[var(--accent)] text-[var(--accent-fg)]"
      : "bg-black/70 text-white";

  if (posterUrl && !imgFailed) {
    return (
      <div className="relative w-16 h-24 shrink-0 rounded-[6px] overflow-hidden bg-[var(--raised)] border border-[var(--border)]">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={posterUrl}
          alt={cleanTitle}
          onError={() => setImgFailed(true)}
          className="w-full h-full object-cover"
        />
        {rank !== undefined && (
          <span
            className={`absolute top-1 left-1 px-1.5 py-0.5 rounded-[4px] font-mono tabular-nums text-[10px] font-medium leading-none ${rankBadgeStyle}`}
          >
            {rank}
          </span>
        )}
      </div>
    );
  }

  return (
    <div
      className={`relative w-16 h-24 shrink-0 rounded-[6px] overflow-hidden ${theme.bg} border border-[var(--border)] flex flex-col justify-between p-1.5 select-none`}
    >
      <div className="flex justify-between items-start">
        {rank !== undefined ? (
          <span className={`px-1.5 py-0.5 rounded-[4px] font-mono tabular-nums text-[10px] font-medium leading-none ${rankBadgeStyle}`}>
            {rank}
          </span>
        ) : (
          <span />
        )}
        <span className="font-mono text-[9px] font-medium text-neutral-300">
          {theme.tag}
        </span>
      </div>

      <div className="text-center my-auto">
        <div className="text-sm font-medium tracking-tight text-white">{initials}</div>
      </div>

      <div className="flex justify-end items-end">
        {year && (
          <span className="font-mono tabular-nums text-[9px] font-normal text-neutral-200 bg-black/40 px-1 py-0.5 rounded-[3px] leading-none">
            {year}
          </span>
        )}
      </div>
    </div>
  );
}
