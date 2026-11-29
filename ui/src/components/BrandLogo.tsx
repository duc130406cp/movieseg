"use client";

export function BrandLogo({ className = "w-7 h-7" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 28 28"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      {/* Film strip frame */}
      <rect
        x="3"
        y="4.5"
        width="16"
        height="19"
        rx="2.5"
        stroke="currentColor"
        strokeWidth="1.6"
      />
      {/* Sprocket holes on left film edge */}
      <line x1="7" y1="4.5" x2="7" y2="23.5" stroke="currentColor" strokeWidth="1.2" opacity="0.55" />
      <rect x="4.5" y="7.5" width="1.4" height="2" rx="0.4" fill="currentColor" opacity="0.65" />
      <rect x="4.5" y="13" width="1.4" height="2" rx="0.4" fill="currentColor" opacity="0.65" />
      <rect x="4.5" y="18.5" width="1.4" height="2" rx="0.4" fill="currentColor" opacity="0.65" />
      {/* Film frame divider */}
      <line x1="7" y1="14" x2="12.5" y2="14" stroke="currentColor" strokeWidth="1.2" opacity="0.45" />
      {/* Magnifying lens inspecting the film strip */}
      <circle
        cx="17.5"
        cy="17"
        r="5.25"
        fill="var(--surface)"
        stroke="var(--accent)"
        strokeWidth="1.8"
      />
      <circle cx="17.5" cy="17" r="1.75" fill="var(--accent)" opacity="0.28" />
      <path
        d="M21.4 20.9L24.8 24.3"
        stroke="var(--accent)"
        strokeWidth="2"
        strokeLinecap="round"
      />
    </svg>
  );
}
