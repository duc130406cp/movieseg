"use client";

import { useEffect, useState, useMemo, useRef } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BrandLogo } from "@/components/BrandLogo";
import { MoviePoster, parseMovieTitle, splitGenres } from "@/components/MoviePoster";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

interface MovieItem {
  movie_id: number;
  title: string;
  original_title?: string;
  english_title?: string;
  genres: string;
  poster_url?: string;
  source?: string;
  release_tag?: string | null;
  is_vietnamese?: boolean;
}

interface RecommendationItem {
  movie_id: number;
  title: string;
  genres: string;
  predicted_rating?: number;
  reason?: string;
  poster_url?: string;
}

interface NewReleaseItem {
  movie_id: number;
  tmdb_id: number;
  title: string;
  original_title: string;
  english_title?: string;
  genres: string;
  tmdb_genres?: string[];
  release_date: string;
  release_status: string;
  release_tag: string | null;
  is_vietnamese: boolean;
  vote_average: number;
  vote_count: number;
  popularity: number;
  cosine_score: number;
  match_score: number;
  reason: string;
  source: string;
  poster_url?: string;
  overview?: string;
}

interface NewReleasesResponse {
  cluster_id: number | null;
  cluster_description: string;
  category: "all" | "now_showing" | "coming_soon" | "vn";
  algorithm: string;
  personalized?: boolean;
  n_favorites_used?: number;
  k: number;
  total_candidates: number;
  fetched_at: string | null;
  tmdb_attribution: string;
  recommendations: NewReleaseItem[];
}

interface UserHistoryItem {
  movie_id: number;
  title: string;
  genres: string;
  rating: number;
  poster_url?: string;
}

interface UserHistoryResponse {
  user_id: number;
  total_rated: number;
  liked_count: number;
  top_genres: string[];
  top_movies: UserHistoryItem[];
}

interface UserClusterData {
  user_id: number;
  cluster: number;
  cluster_description: string;
  demographics: {
    gender?: string;
    age_desc?: string;
    occupation_desc?: string;
  };
}

interface RuleItem {
  antecedent_titles: string[];
  consequent_titles: string[];
  support: number;
  confidence: number;
  lift: number;
  cluster_id?: number;
}

interface EdaStatsData {
  summary: {
    total_ratings_train: number;
    total_users: number;
    total_movies: number;
    sparsity_pct: number;
  };
  rating_distribution: Array<{
    stars: number;
    count: number;
    percentage: number;
  }>;
  long_tail_top: Array<{
    movie_id: number;
    title: string;
    rating_count: number;
  }>;
  top_genres: Array<{
    genre: string;
    count: number;
  }>;
  demographics: {
    gender_pct: { M: number; F: number };
    hopkins_statistic: number;
    chi_square_summary: Array<{
      attribute: string;
      chi2: number;
      p_value: string;
      dof: number;
    }>;
  };
}

interface ClusterItem {
  cluster_id: number;
  user_count: number;
  percentage: number;
  top_genres: string;
}

interface PcaPoint {
  user_id: number;
  cluster: number;
  pca_x: number;
  pca_y: number;
  gender: string;
  age_desc: string;
  occupation_desc: string;
}

interface ClustersSummaryResponse {
  total_clusters: number;
  clusters: ClusterItem[];
  pca_sample_points: PcaPoint[];
}

interface MetricStats {
  mean: number;
  std: number;
}

interface MetricsSchema {
  meta?: {
    split_seed: number;
    model_seeds: number[];
    k: number;
    n_eval_users: number;
  };
  models?: {
    [modelName: string]: {
      [metricName: string]: MetricStats;
    };
  };
}

const CLUSTER_COLORS: Record<number, string> = {
  0: "#d97706",
  1: "#0284c7",
  2: "#059669",
  3: "#dc2626",
  4: "#7c3aed",
};

const RATING_BAR_COLORS: Record<number, string> = {
  1: "#ef4444",
  2: "#f97316",
  3: "#eab308",
  4: "#3b82f6",
  5: "#10b981",
};

const GENRE_BAR_COLORS = [
  "#2563eb",
  "#0891b2",
  "#0d9488",
  "#16a34a",
  "#d97706",
  "#ea580c",
  "#e11d48",
  "#7c3aed",
];

const MODEL_COLORS: Record<string, string> = {
  baseline: "#64748b",
  most_popular: "#0284c7",
  itemcf: "#0891b2",
  global_mf: "#2563eb",
  cluster_aware_mf: "#059669",
  cluster_bias_mf: "#0d9488",
  cluster_popularity: "#d97706",
  ncf: "#e11d48",
};

function getClusterLabel(clusterId: number, topGenres?: string): string {
  if (!topGenres) return `Nhóm sở thích #${clusterId}`;
  const parts = topGenres
    .split(",")
    .map((p) => p.trim())
    .filter(Boolean);
  const firstPctMatch = parts[0]?.match(/([\d.]+)%/);
  const firstPct = firstPctMatch ? parseFloat(firstPctMatch[1]) : 100;
  const names = parts
    .map((part) => part.replace(/\s*\([^)]*\)/g, "").trim())
    .filter(Boolean)
    .slice(0, 2);
  if (names.length === 0) return `Nhóm sở thích #${clusterId}`;
  if (firstPct < 20) return `Đa thể loại · ${names.join(", ")}`;
  return names.join(" / ");
}

function formatDisplayTitle(rawTitle: string): string {
  const { cleanTitle, year } = parseMovieTitle(rawTitle);
  return year ? `${cleanTitle} (${year})` : cleanTitle;
}

function formatReasonText(rawReason?: string): string {
  if (!rawReason) return "";
  return rawReason
    .replace(/Phù hợp Cụm #(\d+)\s*\((.+)\)$/, (_, cid: string, inner: string) => {
      const cleaned = inner.replace(/\(([\d.]+%)\)/g, "$1");
      return `Phù hợp Cụm #${cid} · ${cleaned}`;
    })
    .replace(/\(\s*lift\s+([\d.]+)\s*\)/gi, "· Lift $1×");
}

const MODEL_DISPLAY_NAMES: Record<string, string> = {
  cluster: "Cluster-Aware MF",
  cluster_aware_mf: "Cluster-Aware MF",
  mf: "Global MF",
  global_mf: "Global MF",
  itemcf: "Item-CF",
  ncf: "NCF (PyTorch)",
  baseline: "Baseline",
  most_popular: "MostPop",
  cluster_bias_mf: "ClusterBias MF",
  cluster_popularity: "ClusterPop",
};

const QUICK_MOVIES: MovieItem[] = [
  { movie_id: 1, title: "Toy Story (1995)", genres: "Animation|Children's|Comedy", source: "movielens" },
  { movie_id: 2571, title: "Matrix, The (1999)", genres: "Action|Sci-Fi|Thriller", source: "movielens" },
  { movie_id: 480, title: "Jurassic Park (1993)", genres: "Action|Adventure|Sci-Fi", source: "movielens" },
  { movie_id: 858, title: "Godfather, The (1972)", genres: "Action|Crime|Drama", source: "movielens" },
  { movie_id: 260, title: "Star Wars: Episode IV (1977)", genres: "Action|Adventure|Fantasy|Sci-Fi", source: "movielens" },
  { movie_id: 296, title: "Pulp Fiction (1994)", genres: "Crime|Drama", source: "movielens" },
  { movie_id: 318, title: "Shawshank Redemption, The (1994)", genres: "Drama", source: "movielens" },
  { movie_id: 356, title: "Forrest Gump (1994)", genres: "Comedy|Romance|War", source: "movielens" },
  { movie_id: 2210973, title: "Mai (2024)", genres: "Drama|Romance", source: "tmdb", is_vietnamese: true },
  { movie_id: 1618010, title: "Mắt Biếc (2019)", genres: "Drama|Romance", source: "tmdb", is_vietnamese: true },
  { movie_id: 1567973, title: "Hai Phượng (2019)", genres: "Action|Drama|Thriller", source: "tmdb", is_vietnamese: true },
  { movie_id: 1372058, title: "Tên Cậu Là Gì? (2017)", english_title: "Your Name.", genres: "Animation|Drama|Romance", source: "tmdb" },
  { movie_id: 1000129, title: "Vùng Đất Linh Hồn (2025)", english_title: "Spirited Away", genres: "Adventure|Animation|Children's|Fantasy", source: "tmdb" },
  { movie_id: 1635302, title: "Thanh Gươm Diệt Quỷ: Chuyến Tàu Vô Tận (2020)", english_title: "Demon Slayer -Kimetsu no Yaiba- The Movie: Mugen Train", genres: "Action|Animation|Fantasy", source: "tmdb" },
];

function formatNumber(val: number | undefined | null): string {
  if (val === undefined || val === null || isNaN(val)) return "0";
  const parts = val.toString().split(".");
  parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return parts.join(".");
}

function getRatingColor(rating: number, dark: boolean): string {
  if (rating >= 4.5) return dark ? "#34d399" : "#15803d";
  if (rating >= 4.0) return dark ? "#38bdf8" : "#0284c7";
  if (rating >= 3.0) return dark ? "#fbbf24" : "#d97706";
  return dark ? "#f87171" : "#dc2626";
}

function SunIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4" aria-hidden="true">
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
    </svg>
  );
}

function MoonIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4" aria-hidden="true">
      <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />
    </svg>
  );
}

function CloseIcon({ className = "w-3.5 h-3.5" }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" className={className} aria-hidden="true">
      <path d="M18 6 6 18M6 6l12 12" />
    </svg>
  );
}

function StarIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" className="w-3.5 h-3.5 shrink-0" aria-hidden="true">
      <path d="M12 2.75l2.85 5.77 6.37.93-4.61 4.49 1.09 6.35L12 17.29l-5.7 3 1.09-6.35-4.61-4.49 6.37-.93L12 2.75Z" />
    </svg>
  );
}

export default function Home() {
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [activeTab, setActiveTab] = useState<"eda" | "clusters" | "rules" | "recommend" | "metrics">("eda");
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

  const [edaData, setEdaData] = useState<EdaStatsData | null>(null);
  const [loadingEda, setLoadingEda] = useState<boolean>(false);

  const [clustersSummary, setClustersSummary] = useState<ClustersSummaryResponse | null>(null);
  const [loadingClusters, setLoadingClusters] = useState<boolean>(false);
  const [selectedClusterHighlight, setSelectedClusterHighlight] = useState<number | null>(null);
  const [hoveredPcaPoint, setHoveredPcaPoint] = useState<PcaPoint | null>(null);

  const [ruleClusterId, setRuleClusterId] = useState<string>("all");
  const [ruleSearchId, setRuleSearchId] = useState<string>("");
  const [minLift, setMinLift] = useState<number>(1.2);
  const [minSupport, setMinSupport] = useState<number>(0.04);
  const [rules, setRules] = useState<RuleItem[]>([]);
  const [loadingRules, setLoadingRules] = useState<boolean>(false);

  const [recommendMode, setRecommendMode] = useState<"coldstart" | "sample">("coldstart");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [searchResults, setSearchResults] = useState<MovieItem[]>([]);
  const [searching, setSearching] = useState<boolean>(false);
  const [selectedMovies, setSelectedMovies] = useState<MovieItem[]>([QUICK_MOVIES[0], QUICK_MOVIES[2]]);
  const [coldStartModel, setColdStartModel] = useState<string>("cluster");
  const [coldStartK, setColdStartK] = useState<number>(10);
  const [coldStartResult, setColdStartResult] = useState<{
    predicted_cluster: number;
    cluster_description: string;
    model?: string;
    recommendations: RecommendationItem[];
  } | null>(null);
  const [loadingColdStart, setLoadingColdStart] = useState<boolean>(false);
  const [loadingMoreColdStart, setLoadingMoreColdStart] = useState<boolean>(false);
  const [coldStartError, setColdStartError] = useState<string | null>(null);

  const [sampleUserId, setSampleUserId] = useState<number>(1);
  const [inspectedUserId, setInspectedUserId] = useState<number | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>("cluster_popularity");
  const [sampleRecModel, setSampleRecModel] = useState<string>("cluster_popularity");
  const [topK, setTopK] = useState<number>(10);
  const [sampleRequestedK, setSampleRequestedK] = useState<number>(10);
  const [sampleCluster, setSampleCluster] = useState<UserClusterData | null>(null);
  const [sampleHistory, setSampleHistory] = useState<UserHistoryResponse | null>(null);
  const [sampleRecs, setSampleRecs] = useState<RecommendationItem[]>([]);
  const [sampleExcludedCount, setSampleExcludedCount] = useState<number>(0);
  const [loadingSample, setLoadingSample] = useState<boolean>(false);
  const [loadingMoreSample, setLoadingMoreSample] = useState<boolean>(false);
  const [sampleError, setSampleError] = useState<string | null>(null);

  const [submittedFavIds, setSubmittedFavIds] = useState<number[]>([]);
  const [newReleasesPersonalMode, setNewReleasesPersonalMode] = useState<"cluster" | "personal" | "user">("cluster");
  const [newReleasesCategory, setNewReleasesCategory] = useState<"all" | "now_showing" | "coming_soon" | "vn">("all");
  const [newReleasesClusterId, setNewReleasesClusterId] = useState<number | null>(null);
  const [newReleasesK, setNewReleasesK] = useState<number>(10);
  const [newReleasesData, setNewReleasesData] = useState<NewReleasesResponse | null>(null);
  const [loadingNewReleases, setLoadingNewReleases] = useState<boolean>(false);
  const [loadingMoreNewReleases, setLoadingMoreNewReleases] = useState<boolean>(false);

  const [metricsData, setMetricsData] = useState<MetricsSchema | null>(null);

  useEffect(() => {
    const saved = window.localStorage.getItem("movieseg-theme");
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const initial: "light" | "dark" = saved === "dark" || (!saved && prefersDark) ? "dark" : "light";
    setTheme(initial);
    document.documentElement.classList.toggle("dark", initial === "dark");
  }, []);

  const toggleTheme = () => {
    setTheme((prev) => {
      const next = prev === "dark" ? "light" : "dark";
      document.documentElement.classList.toggle("dark", next === "dark");
      window.localStorage.setItem("movieseg-theme", next);
      return next;
    });
  };

  useEffect(() => {
    let active = true;
    const checkHealth = () => {
      fetch(`${API_BASE}/health`)
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (active) setApiOnline(Boolean(data && data.status === "healthy"));
        })
        .catch(() => {
          if (active) setApiOnline(false);
        });
    };
    checkHealth();
    const intervalMs = apiOnline === true ? 20000 : 3000;
    const timer = window.setInterval(checkHealth, intervalMs);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [apiOnline]);

  useEffect(() => {
    if ((activeTab === "eda" || activeTab === "clusters") && !edaData) {
      setLoadingEda(true);
      fetch(`${API_BASE}/stats/eda`)
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (data) setEdaData(data);
        })
        .catch(() => {})
        .finally(() => setLoadingEda(false));
    }
  }, [activeTab, edaData]);

  useEffect(() => {
    if ((activeTab === "clusters" || activeTab === "rules") && !clustersSummary) {
      setLoadingClusters(true);
      fetch(`${API_BASE}/clusters`)
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (data) setClustersSummary(data);
        })
        .catch(() => {})
        .finally(() => setLoadingClusters(false));
    }
  }, [activeTab, clustersSummary]);

  useEffect(() => {
    if (activeTab === "metrics" && !metricsData) {
      fetch(`${API_BASE}/models/metrics`)
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (data) setMetricsData(data);
        })
        .catch(() => {});
    }
  }, [activeTab, metricsData]);

  const handleFetchRules = async () => {
    setLoadingRules(true);
    try {
      const params = new URLSearchParams();
      if (ruleSearchId.trim()) params.append("movie_id", ruleSearchId.trim());
      if (ruleClusterId !== "all") params.append("cluster_id", ruleClusterId);
      params.append("min_lift", minLift.toString());
      params.append("min_support", minSupport.toString());
      params.append("limit", "20");
      const res = await fetch(`${API_BASE}/rules?${params.toString()}`);
      if (res.ok) {
        const data = await res.json();
        setRules(data.rules || []);
      }
    } catch {
      setRules([]);
    } finally {
      setLoadingRules(false);
    }
  };

  useEffect(() => {
    if (activeTab === "rules" && rules.length === 0) {
      handleFetchRules();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab]);

  const searchDebounceRef = useRef<number | null>(null);
  const searchAbortRef = useRef<AbortController | null>(null);
  const newReleasesAbortRef = useRef<AbortController | null>(null);
  const searchBoxRef = useRef<HTMLDivElement | null>(null);
  const [searchFocused, setSearchFocused] = useState<boolean>(false);

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (searchBoxRef.current && !searchBoxRef.current.contains(event.target as Node)) {
        setSearchFocused(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => {
      document.removeEventListener("mousedown", handleClickOutside);
      if (searchDebounceRef.current) window.clearTimeout(searchDebounceRef.current);
      if (searchAbortRef.current) searchAbortRef.current.abort();
      if (newReleasesAbortRef.current) newReleasesAbortRef.current.abort();
    };
  }, []);

  const handleSearchMovie = (query: string) => {
    setSearchQuery(query);
    setSearchFocused(true);
    if (searchDebounceRef.current) {
      window.clearTimeout(searchDebounceRef.current);
      searchDebounceRef.current = null;
    }
    if (searchAbortRef.current) {
      searchAbortRef.current.abort();
      searchAbortRef.current = null;
    }
    if (!query.trim()) {
      setSearchResults([]);
      setSearching(false);
      return;
    }
    setSearching(true);
    searchDebounceRef.current = window.setTimeout(async () => {
      const controller = new AbortController();
      searchAbortRef.current = controller;
      try {
        const res = await fetch(`${API_BASE}/movies?q=${encodeURIComponent(query.trim())}&limit=8`, {
          signal: controller.signal,
        });
        if (res.ok) {
          const data = await res.json();
          setApiOnline(true);
          setSearchResults(data.movies || []);
        }
      } catch (err) {
        if ((err as Error)?.name === "AbortError") return;
        setSearchResults([]);
      } finally {
        if (searchAbortRef.current === controller) {
          setSearching(false);
        }
      }
    }, 250);
  };

  const handleToggleMovie = (movie: MovieItem) => {
    setSelectedMovies((prev) => {
      const exists = prev.some((m) => m.movie_id === movie.movie_id);
      if (exists) {
        return prev.filter((m) => m.movie_id !== movie.movie_id);
      }
      return [...prev, movie];
    });
  };

  const submittedFavKey = submittedFavIds.join(",");

  const handleSubmitColdStart = async (nextK = 10, isLoadMore = false) => {
    const favIds =
      isLoadMore && submittedFavIds.length > 0
        ? submittedFavIds
        : selectedMovies.map((m) => m.movie_id);
    if (favIds.length === 0) return;
    const activeModel =
      isLoadMore && coldStartResult?.model ? coldStartResult.model : coldStartModel;
    if (isLoadMore) {
      setLoadingMoreColdStart(true);
    } else {
      setLoadingColdStart(true);
    }
    setColdStartError(null);
    try {
      const res = await fetch(`${API_BASE}/recommend/cold-start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          favorite_movie_ids: favIds,
          k: nextK,
          model: activeModel,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setColdStartK(nextK);
        setColdStartResult(data);
        if (!isLoadMore) {
          setSubmittedFavIds(favIds);
          setNewReleasesPersonalMode("personal");
          if (typeof data.predicted_cluster === "number") {
            setNewReleasesClusterId(data.predicted_cluster);
          }
        }
      } else {
        const err = await res.json().catch(() => null);
        setColdStartError(err?.detail || "Không thể tính toán gợi ý cold-start");
      }
    } catch {
      setColdStartError("Không thể kết nối đến backend API");
    } finally {
      setLoadingColdStart(false);
      setLoadingMoreColdStart(false);
    }
  };

  const handleInspectSampleUser = async (uid: number, overrideK?: number, isLoadMore = false) => {
    const safeTopK = Number.isFinite(topK) ? Math.min(50, Math.max(1, Math.round(topK))) : 10;
    const requestK = overrideK ?? safeTopK;
    const activeModel = isLoadMore ? sampleRecModel : selectedModel;
    setSampleUserId(uid);
    if (isLoadMore) {
      setLoadingMoreSample(true);
    } else {
      setLoadingSample(true);
    }
    setSampleError(null);
    try {
      const [clusterRes, recRes, historyRes] = await Promise.all([
        fetch(`${API_BASE}/users/${uid}/cluster`),
        fetch(`${API_BASE}/users/${uid}/recommendations?k=${requestK}&model=${activeModel}`),
        isLoadMore ? Promise.resolve(null) : fetch(`${API_BASE}/users/${uid}/history?limit=8`),
      ]);
      if (clusterRes.ok) {
        const cData = await clusterRes.json();
        setSampleCluster(cData);
        if (!isLoadMore) {
          setInspectedUserId(uid);
          setNewReleasesPersonalMode("user");
          if (typeof cData.cluster === "number") {
            setNewReleasesClusterId(cData.cluster);
          }
        }
      } else if (!isLoadMore) {
        setSampleCluster(null);
        setInspectedUserId(null);
        setNewReleasesPersonalMode((prev) => (prev === "user" ? "cluster" : prev));
      }
      if (historyRes && historyRes.ok) {
        const hData: UserHistoryResponse = await historyRes.json();
        setSampleHistory(hData);
      } else if (!isLoadMore && historyRes) {
        setSampleHistory(null);
      }
      if (recRes.ok) {
        const rData = await recRes.json();
        setSampleRequestedK(requestK);
        setSampleRecModel(rData.model || activeModel);
        setSampleExcludedCount(typeof rData.excluded_watched_count === "number" ? rData.excluded_watched_count : 0);
        setSampleRecs(rData.recommendations || []);
      } else {
        const err = await recRes.json().catch(() => null);
        setSampleRecs([]);
        setSampleExcludedCount(0);
        setSampleError(err?.detail || `Không thể tải gợi ý cho người dùng #${uid} (${activeModel})`);
      }
    } catch {
      setSampleError("Không thể kết nối đến backend API");
    } finally {
      setLoadingSample(false);
      setLoadingMoreSample(false);
    }
  };

  const handleFetchNewReleases = async (
    clusterId: number | null,
    category: "all" | "now_showing" | "coming_soon" | "vn",
    nextK = 10,
    isLoadMore = false,
    options?: { mode?: "cluster" | "personal" | "user"; favKey?: string; userId?: number | null }
  ) => {
    const mode = options?.mode ?? newReleasesPersonalMode;
    const favKey = options?.favKey ?? submittedFavKey;
    const uid = options?.userId ?? inspectedUserId;
    if (newReleasesAbortRef.current) {
      newReleasesAbortRef.current.abort();
      newReleasesAbortRef.current = null;
    }
    const controller = new AbortController();
    newReleasesAbortRef.current = controller;
    if (isLoadMore) {
      setLoadingMoreNewReleases(true);
    } else {
      setLoadingNewReleases(true);
    }
    try {
      const params = new URLSearchParams();
      if (clusterId !== null) params.append("cluster_id", clusterId.toString());
      params.append("category", category);
      params.append("k", nextK.toString());
      if (mode === "personal" && favKey) {
        params.append("favorite_movie_ids", favKey);
      } else if (mode === "user" && uid !== null) {
        params.append("user_id", uid.toString());
      }
      const res = await fetch(`${API_BASE}/recommend/new-releases?${params.toString()}`, {
        signal: controller.signal,
      });
      if (res.ok) {
        const data: NewReleasesResponse = await res.json();
        setNewReleasesK(nextK);
        setNewReleasesData(data);
      } else {
        setNewReleasesData(null);
      }
    } catch (err) {
      if ((err as Error)?.name === "AbortError") return;
      setNewReleasesData(null);
    } finally {
      if (newReleasesAbortRef.current === controller) {
        setLoadingNewReleases(false);
        setLoadingMoreNewReleases(false);
      }
    }
  };

  useEffect(() => {
    if (activeTab === "recommend") {
      handleFetchNewReleases(newReleasesClusterId, newReleasesCategory, 10, false, {
        mode: newReleasesPersonalMode,
        favKey: submittedFavKey,
        userId: inspectedUserId,
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab, newReleasesClusterId, newReleasesCategory, newReleasesPersonalMode, submittedFavKey, inspectedUserId]);

  const metricsRows = useMemo(() => {
    if (!metricsData?.models) return [];
    const order = [
      "baseline",
      "most_popular",
      "itemcf",
      "global_mf",
      "cluster_aware_mf",
      "cluster_bias_mf",
      "cluster_popularity",
      "ncf",
    ];
    const entries = Object.entries(metricsData.models);
    entries.sort(([a], [b]) => {
      const ia = order.indexOf(a);
      const ib = order.indexOf(b);
      return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
    });
    return entries.map(([key, m]) => ({
      key,
      name: MODEL_DISPLAY_NAMES[key] || key,
      rmse: Number((m.RMSE?.mean ?? 0).toFixed(4)),
      rmseStd: Number((m.RMSE?.std ?? 0).toFixed(4)),
      mae: Number((m.MAE?.mean ?? 0).toFixed(4)),
      maeStd: Number((m.MAE?.std ?? 0).toFixed(4)),
      p10: Number((m["P@10"]?.mean ?? 0).toFixed(4)),
      p10Std: Number((m["P@10"]?.std ?? 0).toFixed(4)),
      r10: Number((m["R@10"]?.mean ?? 0).toFixed(4)),
      r10Std: Number((m["R@10"]?.std ?? 0).toFixed(4)),
      ndcg10: Number((m["NDCG@10"]?.mean ?? 0).toFixed(4)),
      ndcg10Std: Number((m["NDCG@10"]?.std ?? 0).toFixed(4)),
      coveragePct: Number(((m.coverage?.mean ?? 0) * 100).toFixed(2)),
      coverageStdPct: Number(((m.coverage?.std ?? 0) * 100).toFixed(2)),
      diversity: Number((m.diversity?.mean ?? 0).toFixed(3)),
      diversityStd: Number((m.diversity?.std ?? 0).toFixed(3)),
      novelty: Number((m.novelty?.mean ?? 0).toFixed(2)),
      noveltyStd: Number((m.novelty?.std ?? 0).toFixed(2)),
    }));
  }, [metricsData]);

  const metricsWinners = useMemo(() => {
    if (metricsRows.length === 0) return null;
    const bestRmse = [...metricsRows].filter((r) => r.rmse > 0).sort((a, b) => a.rmse - b.rmse)[0];
    const bestNdcg = [...metricsRows].sort((a, b) => b.ndcg10 - a.ndcg10)[0];
    const bestCov = [...metricsRows].sort((a, b) => b.coveragePct - a.coveragePct)[0];
    return { bestRmse, bestNdcg, bestCov };
  }, [metricsRows]);

  const ratingChartData = useMemo(() => {
    const raw = edaData?.rating_distribution || [
      { stars: 1, count: 38488, percentage: 5.5 },
      { stars: 2, count: 75266, percentage: 10.76 },
      { stars: 3, count: 182837, percentage: 26.15 },
      { stars: 4, count: 244280, percentage: 34.93 },
      { stars: 5, count: 158417, percentage: 22.65 },
    ];
    return [...raw]
      .sort((a, b) => a.stars - b.stars)
      .map((r) => ({ label: `${r.stars} sao`, stars: r.stars, count: r.count, percentage: r.percentage }));
  }, [edaData]);

  const topGenresChartData = useMemo(() => {
    return (edaData?.top_genres || [
      { genre: "Comedy", count: 250000 },
      { genre: "Drama", count: 240000 },
      { genre: "Action", count: 180000 },
    ]).slice(0, 8);
  }, [edaData]);

  const pcaBounds = useMemo(() => {
    if (!clustersSummary || clustersSummary.pca_sample_points.length === 0) {
      return { minX: -1, maxX: 1, minY: -1, maxY: 1 };
    }
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (const pt of clustersSummary.pca_sample_points) {
      if (pt.pca_x < minX) minX = pt.pca_x;
      if (pt.pca_x > maxX) maxX = pt.pca_x;
      if (pt.pca_y < minY) minY = pt.pca_y;
      if (pt.pca_y > maxY) maxY = pt.pca_y;
    }
    const padX = (maxX - minX) * 0.08 || 0.1;
    const padY = (maxY - minY) * 0.08 || 0.1;
    return { minX: minX - padX, maxX: maxX + padX, minY: minY - padY, maxY: maxY + padY };
  }, [clustersSummary]);

  const isDark = theme === "dark";
  const accentColor = isDark ? "#60a5fa" : "#2563eb";
  const gridStroke = isDark ? "rgba(241,245,249,0.08)" : "rgba(15,23,42,0.08)";
  const axisTickColor = isDark ? "#94a3b8" : "#64748b";
  const errorStroke = isDark ? "#f1f5f9" : "#111827";
  const tooltipStyle = {
    backgroundColor: isDark ? "#161920" : "#ffffff",
    border: `1px solid ${isDark ? "rgba(241,245,249,0.16)" : "rgba(15,23,42,0.12)"}`,
    borderRadius: "8px",
    fontSize: "12px",
    color: isDark ? "#f1f5f9" : "#111827",
  };

  const tabs: Array<{ id: "eda" | "clusters" | "rules" | "recommend" | "metrics"; label: string }> = [
    { id: "eda", label: "Khám phá dữ liệu" },
    { id: "clusters", label: "Phân khúc khán giả" },
    { id: "rules", label: "Luật kết hợp" },
    { id: "recommend", label: "Gợi ý phim" },
    { id: "metrics", label: "So sánh mô hình" },
  ];

  const primaryBtnClass =
    "h-9 px-4 rounded-[8px] text-[13px] font-medium transition-colors duration-150 active:scale-[0.98] disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/40 bg-[var(--text-primary)] text-[var(--bg)] hover:opacity-90";
  const secondaryBtnClass =
    "h-9 px-3 rounded-[8px] text-[13px] font-medium transition-colors duration-150 active:scale-[0.98] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/40 bg-[var(--surface)] text-[var(--text-secondary)] border border-[var(--border)] hover:bg-[var(--raised)] hover:text-[var(--text-primary)]";
  const inputClass =
    "w-full h-9 px-3 text-[13px] rounded-[8px] border border-[var(--border)] bg-[var(--bg)] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none focus:border-[var(--accent)] transition-colors duration-150";

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg)] text-[var(--text-primary)]">
      {/* Quiet 56px Top Bar */}
      <header className="sticky top-0 z-30 h-14 border-b border-[var(--border)] bg-[var(--surface)]">
        <div className="max-w-[1320px] h-full mx-auto px-4 sm:px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5 shrink-0">
            <BrandLogo className="w-7 h-7 text-[var(--text-primary)]" />
            <span className="text-[17px] font-semibold tracking-tight text-[var(--text-primary)]">
              MovieSeg
            </span>
          </div>

          <nav className="hidden md:flex items-center gap-1 h-full" aria-label="Điều hướng chính">
            {tabs.map((tab) => {
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`relative h-full px-3.5 text-[13px] font-medium transition-colors duration-150 focus:outline-none ${
                    isActive
                      ? "text-[var(--text-primary)]"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {tab.label}
                  {isActive && (
                    <span className="absolute bottom-0 inset-x-3 h-[2px] bg-[var(--accent)]" />
                  )}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <div className="flex items-center gap-1.5 text-[12px] font-mono text-[var(--text-muted)]">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  apiOnline === true
                    ? "bg-[var(--positive)]"
                    : apiOnline === false
                    ? "bg-[var(--negative)]"
                    : "bg-[var(--text-muted)]"
                }`}
              />
              <span>{apiOnline === true ? "Online" : apiOnline === false ? "Offline" : "..."}</span>
            </div>

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? "Chuyển sang giao diện sáng" : "Chuyển sang giao diện tối"}
              title={isDark ? "Giao diện sáng" : "Giao diện tối"}
              className="w-8 h-8 rounded-[8px] flex items-center justify-center border border-[var(--border)] bg-[var(--raised)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors duration-150 focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/40"
            >
              {isDark ? <SunIcon /> : <MoonIcon />}
            </button>
          </div>
        </div>
      </header>

      {/* Mobile Nav */}
      <div className="md:hidden border-b border-[var(--border)] bg-[var(--surface)] overflow-x-auto">
        <div className="flex items-center gap-1 px-4 py-2 min-w-max">
          {tabs.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`h-8 px-3 rounded-[8px] text-[13px] font-medium transition-colors duration-150 ${
                  isActive
                    ? "bg-[var(--raised)] text-[var(--text-primary)] border border-[var(--border-strong)]"
                    : "text-[var(--text-secondary)]"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      <main className="flex-1 w-full max-w-[1320px] mx-auto px-4 sm:px-6 py-6 sm:py-8">
        {/* TAB 1: EDA */}
        {activeTab === "eda" && (
          <div className="space-y-6">
            <div>
              <h1 className="text-[24px] font-medium tracking-tight text-[var(--text-primary)]">
                Khám phá dữ liệu MovieLens 1M
              </h1>
              <p className="text-[14px] text-[var(--text-secondary)] mt-1">
                Phân phối đánh giá, cơ cấu thể loại, hiện tượng long-tail và kiểm định nhân khẩu học trên tập huấn luyện
              </p>
            </div>

            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)]">
                <span className="text-[13px] text-[var(--text-secondary)] block">Lượt đánh giá huấn luyện</span>
                <span className="text-[28px] font-medium leading-none font-mono tabular-nums text-[var(--text-primary)] mt-2 block">
                  {edaData?.summary.total_ratings_train ? formatNumber(edaData.summary.total_ratings_train) : "699,288"}
                </span>
                <span className="text-[12px] tabular-nums text-[var(--text-muted)] block mt-2">
                  Trên tổng 1,000,209 lượt
                </span>
              </div>

              <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)]">
                <span className="text-[13px] text-[var(--text-secondary)] block">Người dùng</span>
                <span className="text-[28px] font-medium leading-none font-mono tabular-nums text-[var(--text-primary)] mt-2 block">
                  {edaData?.summary.total_users ? formatNumber(edaData.summary.total_users) : "6,040"}
                </span>
                <span className="text-[12px] text-[var(--text-muted)] block mt-2">
                  Hồ sơ MovieLens 1M
                </span>
              </div>

              <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)]">
                <span className="text-[13px] text-[var(--text-secondary)] block">Danh mục phim</span>
                <span className="text-[28px] font-medium leading-none font-mono tabular-nums text-[var(--text-primary)] mt-2 block">
                  {edaData?.summary.total_movies ? formatNumber(edaData.summary.total_movies) : "3,883"}
                </span>
                <span className="text-[12px] tabular-nums text-[var(--text-muted)] block mt-2">
                  Gồm 18 thể loại
                </span>
              </div>

              <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)]">
                <span className="text-[13px] text-[var(--text-secondary)] block">Độ thưa ma trận</span>
                <span className="text-[28px] font-medium leading-none font-mono tabular-nums text-[var(--accent)] mt-2 block">
                  {edaData?.summary.sparsity_pct !== undefined ? `${edaData.summary.sparsity_pct.toFixed(2)}%` : "97.02%"}
                </span>
                <span className="text-[12px] tabular-nums text-[var(--text-muted)] block mt-2">
                  Mật độ {edaData?.summary.sparsity_pct !== undefined ? `${(100 - edaData.summary.sparsity_pct).toFixed(2)}%` : "2.98%"}
                </span>
              </div>
            </div>

            {/* Asymmetric 7:5 row: Primary Chart + Ranked Long-tail list */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-7 bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-4">
                <div className="flex justify-between items-baseline">
                  <div>
                    <h2 className="text-[15px] font-medium text-[var(--text-primary)]">Phân phối điểm đánh giá</h2>
                    <p className="text-[13px] text-[var(--text-muted)] mt-0.5">
                      Phân bổ theo thang 1 đến 5 sao trên tập huấn luyện
                    </p>
                  </div>
                  {loadingEda && <span className="text-[12px] text-[var(--text-muted)]">Đang tải...</span>}
                </div>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={ratingChartData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} vertical={false} />
                      <XAxis dataKey="label" tick={{ fontSize: 12, fill: axisTickColor }} axisLine={false} tickLine={false} />
                      <YAxis
                        tick={{ fontSize: 11, fill: axisTickColor }}
                        tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip
                        contentStyle={tooltipStyle}
                        formatter={(value) => [`${formatNumber(Number(value ?? 0))} lượt`, "Số đánh giá"]}
                      />
                      <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                        {ratingChartData.map((entry) => (
                          <Cell
                            key={entry.stars}
                            fill={RATING_BAR_COLORS[entry.stars] || accentColor}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="lg:col-span-5 bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-3">
                <div>
                  <h2 className="text-[15px] font-medium text-[var(--text-primary)]">Hiện tượng Long-tail</h2>
                  <p className="text-[13px] text-[var(--text-muted)] mt-0.5">
                    Các phim có lượng đánh giá cao nhất tập huấn luyện
                  </p>
                </div>
                <div className="divide-y divide-[var(--border)] max-h-64 overflow-y-auto pr-1">
                  {(edaData?.long_tail_top || []).map((m, idx) => {
                    const parsed = parseMovieTitle(m.title);
                    return (
                      <div key={m.movie_id} className="h-9 flex justify-between items-center text-[13px] gap-3">
                        <span className="text-[var(--text-primary)] truncate">
                          <span className="inline-block w-6 font-mono tabular-nums text-[12px] text-[var(--text-muted)]">
                            {idx + 1}.
                          </span>
                          {parsed.cleanTitle}
                          {parsed.year && (
                            <span className="font-mono text-[12px] text-[var(--text-muted)] ml-1.5">
                              {parsed.year}
                            </span>
                          )}
                        </span>
                        <span className="tabular-nums text-[12px] text-[var(--text-secondary)] shrink-0">
                          <span className="font-mono">{formatNumber(m.rating_count)}</span> lượt
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Second 7:5 row: Top Genres + Demographics */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-7 bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-4">
                <div>
                  <h2 className="text-[15px] font-medium text-[var(--text-primary)]">Top thể loại theo lượt tương tác</h2>
                  <p className="text-[13px] text-[var(--text-muted)] mt-0.5">
                    8 thể loại xuất hiện nhiều nhất trong lịch sử đánh giá
                  </p>
                </div>
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={topGenresChartData} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} horizontal={false} />
                      <XAxis
                        type="number"
                        tick={{ fontSize: 11, fill: axisTickColor }}
                        tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis
                        type="category"
                        dataKey="genre"
                        tick={{ fontSize: 12, fill: axisTickColor }}
                        width={76}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip
                        contentStyle={tooltipStyle}
                        formatter={(value) => [`${formatNumber(Number(value ?? 0))} lượt`, "Tương tác"]}
                      />
                      <Bar dataKey="count" radius={[0, 4, 4, 0]}>
                        {topGenresChartData.map((entry, idx) => (
                          <Cell key={entry.genre} fill={GENRE_BAR_COLORS[idx % GENRE_BAR_COLORS.length]} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="lg:col-span-5 bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-4">
                <div>
                  <h2 className="text-[15px] font-medium text-[var(--text-primary)]">Nhân khẩu học và kiểm định</h2>
                  <p className="text-[13px] text-[var(--text-muted)] mt-0.5">
                    Cơ cấu giới tính, tính phân cụm Hopkins và Chi-square
                  </p>
                </div>

                <div className="space-y-2 text-[13px]">
                  <div className="flex justify-between">
                    <span className="text-[var(--text-secondary)]">Tỷ lệ giới tính</span>
                    <span className="tabular-nums text-[var(--text-primary)]">
                      Nam <span className="font-mono">{(edaData?.demographics.gender_pct.M ?? 71.7).toFixed(2)}%</span> · Nữ{" "}
                      <span className="font-mono">{(edaData?.demographics.gender_pct.F ?? 28.3).toFixed(2)}%</span>
                    </span>
                  </div>
                  <div className="w-full h-2.5 rounded-[4px] bg-[#ec4899] overflow-hidden">
                    <div
                      className="h-full bg-[#2563eb]"
                      style={{ width: `${edaData?.demographics.gender_pct.M ?? 71.7}%` }}
                    />
                  </div>
                </div>

                <div className="flex justify-between items-center py-2.5 border-y border-[var(--border)] text-[13px]">
                  <span className="text-[var(--text-secondary)]">Chỉ số Hopkins</span>
                  <span className="font-mono tabular-nums font-medium text-[var(--accent)]">
                    H ={" "}
                    {typeof edaData?.demographics.hopkins_statistic === "number"
                      ? edaData.demographics.hopkins_statistic.toFixed(4)
                      : "—"}
                  </span>
                </div>

                <div className="space-y-2 text-[13px]">
                  <span className="text-[var(--text-secondary)] block">Kiểm định Chi-square theo nhân khẩu học</span>
                  <div className="space-y-1.5">
                    {(edaData?.demographics.chi_square_summary || []).map((row) => (
                      <div
                        key={row.attribute}
                        className="flex justify-between items-center py-1.5 px-3 rounded-[8px] bg-[var(--raised)] text-[12px]"
                      >
                        <span className="text-[var(--text-primary)]">{row.attribute}</span>
                        <span className="font-mono tabular-nums text-[var(--text-secondary)]">
                          Chi2 = {row.chi2} · p = {row.p_value}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: CLUSTERS */}
        {activeTab === "clusters" && (
          <div className="space-y-6">
            <div>
              <h1 className="text-[24px] font-medium tracking-tight text-[var(--text-primary)]">
                Phân khúc khán giả K-Means
              </h1>
              <p className="text-[14px] text-[var(--text-secondary)] mt-1">
                5 phân khúc rút ra từ vector sở thích thể loại chuẩn hóa L1 trên tập huấn luyện
              </p>
            </div>

            <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-4">
              <div className="flex justify-between items-baseline">
                <h2 className="text-[15px] font-medium text-[var(--text-primary)]">Bảng tổng hợp 5 cụm</h2>
                {loadingClusters && <span className="text-[12px] text-[var(--text-muted)]">Đang tải...</span>}
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-[13px] text-left">
                  <thead className="text-[var(--text-muted)] border-b border-[var(--border)]">
                    <tr>
                      <th className="py-2.5 px-3 font-medium">Mã cụm</th>
                      <th className="py-2.5 px-3 font-medium">Phân khúc</th>
                      <th className="py-2.5 px-3 font-medium">Thể loại đặc trưng</th>
                      <th className="py-2.5 px-3 font-medium text-right">Số người dùng</th>
                      <th className="py-2.5 px-3 font-medium text-right">Tỷ lệ (%)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {(clustersSummary?.clusters || [
                      { cluster_id: 0, user_count: 1299, percentage: 21.51, top_genres: "Action (20.8%), Sci-Fi (14.0%), Thriller (11.3%)" },
                      { cluster_id: 1, user_count: 2534, percentage: 41.95, top_genres: "Drama (16.8%), Comedy (16.5%), Action (11.3%)" },
                      { cluster_id: 2, user_count: 783, percentage: 12.96, top_genres: "Comedy (34.9%), Drama (16.0%), Romance (11.6%)" },
                      { cluster_id: 3, user_count: 1319, percentage: 21.84, top_genres: "Drama (33.2%), Comedy (15.2%), Romance (8.7%)" },
                      { cluster_id: 4, user_count: 105, percentage: 1.74, top_genres: "Horror (33.8%), Thriller (11.9%), Comedy (10.4%)" },
                    ]).map((c) => {
                      const isHighlighted = selectedClusterHighlight === null || selectedClusterHighlight === c.cluster_id;
                      const isSelected = selectedClusterHighlight === c.cluster_id;
                      return (
                        <tr
                          key={c.cluster_id}
                          onClick={() => setSelectedClusterHighlight((prev) => (prev === c.cluster_id ? null : c.cluster_id))}
                          className={`cursor-pointer transition-colors duration-150 ${
                            isSelected ? "bg-[var(--raised)]" : "hover:bg-[var(--raised)]/60"
                          } ${isHighlighted ? "" : "opacity-40"}`}
                        >
                          <td className="py-2.5 px-3 font-medium whitespace-nowrap">
                            <span className="inline-flex items-center gap-2">
                              <span
                                className="w-2 h-2 rounded-full"
                                style={{ backgroundColor: CLUSTER_COLORS[c.cluster_id] || accentColor }}
                              />
                              <span>
                                Cụm <span className="font-mono">#{c.cluster_id}</span>
                              </span>
                            </span>
                          </td>
                          <td className="py-2.5 px-3 font-medium text-[var(--text-primary)]">
                            {getClusterLabel(c.cluster_id, c.top_genres)}
                          </td>
                          <td className="py-2.5 px-3 text-[var(--text-secondary)]">{c.top_genres}</td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[var(--text-primary)]">
                            {formatNumber(c.user_count)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                            {c.percentage.toFixed(2)}%
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* PCA 2D SCATTER PLOT */}
            <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-4">
              <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-3">
                <div>
                  <h2 className="text-[15px] font-medium text-[var(--text-primary)]">
                    Không gian sở thích khán giả qua PCA 2D
                  </h2>
                  <p className="text-[13px] text-[var(--text-muted)] mt-0.5">
                    Mẫu {formatNumber(clustersSummary?.pca_sample_points.length || 744)} người dùng chiếu lên PC1 và PC2. Di chuột vào điểm để xem hồ sơ
                  </p>
                </div>
                <div className="flex items-center gap-1.5 shrink-0 flex-wrap">
                  <button
                    type="button"
                    onClick={() => setSelectedClusterHighlight(null)}
                    className={`h-8 px-2.5 text-[12px] rounded-[6px] font-medium border transition-colors duration-150 ${
                      selectedClusterHighlight === null
                        ? "bg-[var(--text-primary)] text-[var(--bg)] border-transparent"
                        : "bg-[var(--surface)] text-[var(--text-secondary)] border-[var(--border)] hover:bg-[var(--raised)]"
                    }`}
                  >
                    Tất cả
                  </button>
                  {[0, 1, 2, 3, 4].map((cid) => (
                    <button
                      key={cid}
                      type="button"
                      onClick={() => setSelectedClusterHighlight((prev) => (prev === cid ? null : cid))}
                      className={`h-8 px-2.5 text-[12px] rounded-[6px] font-medium border transition-colors duration-150 inline-flex items-center gap-1.5 ${
                        selectedClusterHighlight === cid
                          ? "bg-[var(--raised)] text-[var(--text-primary)] border-[var(--border-strong)]"
                          : "bg-[var(--surface)] text-[var(--text-secondary)] border-[var(--border)] hover:bg-[var(--raised)]"
                      }`}
                    >
                      <span className="w-2 h-2 rounded-full" style={{ backgroundColor: CLUSTER_COLORS[cid] }} />
                      Cụm {cid}
                    </button>
                  ))}
                </div>
              </div>

              <div className="relative border border-[var(--border)] rounded-[8px] p-3 bg-[var(--bg)]">
                <svg viewBox="0 0 680 340" className="w-full h-72 sm:h-80 select-none overflow-visible">
                  <line x1="40" y1="20" x2="40" y2="300" stroke={gridStroke} strokeDasharray="3 3" />
                  <line x1="40" y1="300" x2="660" y2="300" stroke={gridStroke} strokeDasharray="3 3" />
                  <line x1="40" y1="160" x2="660" y2="160" stroke={gridStroke} strokeDasharray="2 2" />
                  <line x1="350" y1="20" x2="350" y2="300" stroke={gridStroke} strokeDasharray="2 2" />

                  <text x="350" y="325" textAnchor="middle" fill={axisTickColor} className="text-[11px]">
                    Trục chính PC1
                  </text>
                  <text
                    x="15"
                    y="160"
                    textAnchor="middle"
                    transform="rotate(-90 15 160)"
                    fill={axisTickColor}
                    className="text-[11px]"
                  >
                    Trục chính PC2
                  </text>

                  {(clustersSummary?.pca_sample_points || []).map((pt) => {
                    const width = 620;
                    const height = 280;
                    const offsetX = 40;
                    const offsetY = 20;

                    const normX = (pt.pca_x - pcaBounds.minX) / (pcaBounds.maxX - pcaBounds.minX || 1);
                    const normY = (pt.pca_y - pcaBounds.minY) / (pcaBounds.maxY - pcaBounds.minY || 1);

                    const cx = offsetX + normX * width;
                    const cy = offsetY + (1 - normY) * height;

                    const isDimmed = selectedClusterHighlight !== null && selectedClusterHighlight !== pt.cluster;
                    const isHovered = hoveredPcaPoint?.user_id === pt.user_id;

                    return (
                      <circle
                        key={pt.user_id}
                        cx={cx}
                        cy={cy}
                        r={isHovered ? 6 : isDimmed ? 2.5 : 4}
                        fill={CLUSTER_COLORS[pt.cluster] || accentColor}
                        opacity={isDimmed ? 0.18 : isHovered ? 1.0 : 0.78}
                        stroke={isHovered ? (isDark ? "#ededed" : "#171717") : isDark ? "#141415" : "#ffffff"}
                        strokeWidth={isHovered ? 1.8 : 0.7}
                        className="cursor-pointer transition-opacity duration-150"
                        onMouseEnter={() => setHoveredPcaPoint(pt)}
                        onMouseLeave={() => setHoveredPcaPoint(null)}
                      />
                    );
                  })}
                </svg>

                {hoveredPcaPoint && (
                  <div className="absolute top-4 right-4 bg-[var(--surface)] p-3 rounded-[8px] border border-[var(--border-strong)] text-[12px] space-y-1 z-10 max-w-xs">
                    <div className="font-medium text-[var(--text-primary)] flex justify-between items-center gap-3">
                      <span>
                        Người dùng <span className="font-mono">#{hoveredPcaPoint.user_id}</span>
                      </span>
                      <span className="inline-flex items-center gap-1.5 text-[11px] text-[var(--text-secondary)]">
                        <span
                          className="w-2 h-2 rounded-full"
                          style={{ backgroundColor: CLUSTER_COLORS[hoveredPcaPoint.cluster] }}
                        />
                        Cụm <span className="font-mono">#{hoveredPcaPoint.cluster}</span>
                      </span>
                    </div>
                    <div className="text-[var(--text-secondary)]">
                      {hoveredPcaPoint.gender === "M" ? "Nam" : "Nữ"} · Tuổi {hoveredPcaPoint.age_desc || "Không rõ"}
                    </div>
                    <div className="text-[var(--text-secondary)]">
                      Nghề nghiệp: {hoveredPcaPoint.occupation_desc || "Khác"}
                    </div>
                    <div className="font-mono tabular-nums text-[11px] text-[var(--text-muted)]">
                      PC1: {hoveredPcaPoint.pca_x.toFixed(3)} · PC2: {hoveredPcaPoint.pca_y.toFixed(3)}
                    </div>
                  </div>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-3">
                <h2 className="text-[15px] font-medium text-[var(--text-primary)]">Kiểm định Chi-square</h2>
                <div className="space-y-2 text-[13px]">
                  {(edaData?.demographics.chi_square_summary || []).map((row) => (
                    <div key={row.attribute} className="p-3 bg-[var(--raised)] rounded-[8px] border border-[var(--border)]">
                      <div className="font-medium text-[var(--text-primary)]">{row.attribute}</div>
                      <div className="text-[var(--text-secondary)] tabular-nums text-[12px] mt-0.5">
                        <span className="font-mono">Chi2: {row.chi2} · p-value: {row.p_value}</span> · Bậc tự do:{" "}
                        <span className="font-mono">{row.dof}</span>
                      </div>
                    </div>
                  ))}
                </div>
                <p className="text-[13px] text-[var(--text-muted)]">
                  Toàn bộ p-value đều nhỏ hơn 0.001, bác bỏ giả thuyết H0; sở thích thể loại có liên hệ có ý nghĩa thống kê với các biến nhân khẩu học.
                </p>
              </div>

              <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-3">
                <h2 className="text-[15px] font-medium text-[var(--text-primary)]">Lập luận lựa chọn k = 5</h2>
                <p className="text-[13px] text-[var(--text-secondary)] leading-relaxed">
                  Hệ số Silhouette đạt giá trị cao nhất tại k = 2 với 0.217, tuy nhiên việc phân tách thành 2 cụm chỉ chia thô giữa phim giải trí và tâm lý, chưa phản ánh đủ sự phân hóa hành vi xem phim.
                </p>
                <p className="text-[13px] text-[var(--text-secondary)] leading-relaxed">
                  Việc chọn k = 5 với Silhouette = 0.191 và Davies-Bouldin = 1.42 nhận diện rõ 5 xu hướng thưởng thức điện ảnh đặc thù, tạo cơ sở phân hóa mô hình Matrix Factorization theo cụm.
                </p>
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: RULES */}
        {activeTab === "rules" && (
          <div className="space-y-6">
            <div>
              <h1 className="text-[24px] font-medium tracking-tight text-[var(--text-primary)]">
                Luật kết hợp FP-Growth
              </h1>
              <p className="text-[14px] text-[var(--text-secondary)] mt-1">
                Khai thác các cặp phim thường cùng nhận đánh giá từ 4 sao trở lên trên toàn tập hoặc riêng từng phân khúc
              </p>
            </div>

            <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)]">
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
                <div>
                  <label htmlFor="rule-cluster" className="block text-[12px] text-[var(--text-secondary)] mb-1.5">Phân khúc khán giả</label>
                  <select
                    id="rule-cluster"
                    name="ruleClusterId"
                    value={ruleClusterId}
                    onChange={(e) => setRuleClusterId(e.target.value)}
                    className={inputClass}
                  >
                    <option value="all">Toàn bộ dữ liệu</option>
                    {(clustersSummary?.clusters || [0, 1, 2, 3, 4].map((id) => ({ cluster_id: id, top_genres: "" }))).map(
                      (c) => (
                        <option key={c.cluster_id} value={String(c.cluster_id)}>
                          Cụm {c.cluster_id} - {getClusterLabel(c.cluster_id, c.top_genres)}
                        </option>
                      )
                    )}
                  </select>
                </div>
                <div>
                  <label htmlFor="rule-movie-id" className="block text-[12px] text-[var(--text-secondary)] mb-1.5">Mã phim</label>
                  <input
                    id="rule-movie-id"
                    name="ruleSearchId"
                    type="number"
                    placeholder="Tất cả phim"
                    value={ruleSearchId}
                    onChange={(e) => setRuleSearchId(e.target.value)}
                    className={`${inputClass} font-mono tabular-nums`}
                  />
                </div>
                <div>
                  <label htmlFor="rule-min-lift" className="block text-[12px] text-[var(--text-secondary)] mb-1.5">Ngưỡng Lift tối thiểu</label>
                  <input
                    id="rule-min-lift"
                    name="minLift"
                    type="number"
                    step="0.1"
                    min="1.0"
                    value={minLift}
                    onChange={(e) => setMinLift(Number(e.target.value))}
                    className={`${inputClass} font-mono tabular-nums`}
                  />
                </div>
                <div>
                  <label htmlFor="rule-min-support" className="block text-[12px] text-[var(--text-secondary)] mb-1.5">Ngưỡng Support tối thiểu</label>
                  <input
                    id="rule-min-support"
                    name="minSupport"
                    type="number"
                    step="0.01"
                    min="0.01"
                    max="0.5"
                    value={minSupport}
                    onChange={(e) => setMinSupport(Number(e.target.value))}
                    className={`${inputClass} font-mono tabular-nums`}
                  />
                </div>
                <div className="flex items-end">
                  <button
                    type="button"
                    onClick={handleFetchRules}
                    disabled={loadingRules}
                    className={`${primaryBtnClass} w-full`}
                  >
                    {loadingRules ? "Đang tra cứu..." : "Tìm luật kết hợp"}
                  </button>
                </div>
              </div>
            </div>

            {rules.length > 0 ? (
              <div className="bg-[var(--surface)] rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] overflow-x-auto">
                <table className="w-full text-[13px] text-left">
                  <thead className="text-[var(--text-muted)] border-b border-[var(--border)]">
                    <tr>
                      <th className="py-3 px-4 font-medium">Tiền đề</th>
                      <th className="py-3 px-4 font-medium">Hệ quả</th>
                      <th className="py-3 px-4 font-medium whitespace-nowrap">Phạm vi</th>
                      <th className="py-3 px-4 font-medium text-right whitespace-nowrap">Độ hỗ trợ</th>
                      <th className="py-3 px-4 font-medium text-right whitespace-nowrap">Độ tin cậy</th>
                      <th className="py-3 px-4 font-medium text-right whitespace-nowrap">Hệ số Lift</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {rules.map((r, i) => (
                      <tr key={i} className="hover:bg-[var(--raised)]/60 transition-colors duration-150">
                        <td className="py-3 px-4 text-[var(--text-primary)] font-medium">
                          {r.antecedent_titles.map(formatDisplayTitle).join(", ")}
                        </td>
                        <td className="py-3 px-4 text-[var(--text-secondary)]">
                          {r.consequent_titles.map(formatDisplayTitle).join(", ")}
                        </td>
                        <td className="py-3 px-4 whitespace-nowrap">
                          {r.cluster_id !== undefined ? (
                            <span className="inline-flex items-center gap-1.5 text-[12px] text-[var(--text-secondary)]">
                              <span
                                className="w-2 h-2 rounded-full"
                                style={{ backgroundColor: CLUSTER_COLORS[r.cluster_id] || accentColor }}
                              />
                              Cụm <span className="font-mono">#{r.cluster_id}</span>
                            </span>
                          ) : (
                            <span className="text-[12px] text-[var(--text-muted)]">Toàn bộ</span>
                          )}
                        </td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                          {(r.support * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                          {(r.confidence * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums font-medium text-[var(--accent)] whitespace-nowrap">
                          {r.lift.toFixed(2)}×
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="text-center py-10 text-[13px] text-[var(--text-muted)] bg-[var(--surface)] rounded-[12px] border border-[var(--border)]">
                {loadingRules ? "Đang truy vấn dữ liệu từ API..." : "Không tìm thấy luật phù hợp với bộ lọc. Thử giảm Min Lift hoặc đổi cụm"}
              </div>
            )}
          </div>
        )}

        {/* TAB 4: RECOMMEND */}
        {activeTab === "recommend" && (
          <div className="space-y-6">
            <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
              <div>
                <h1 className="text-[24px] font-medium tracking-tight text-[var(--text-primary)]">
                  Gợi ý phim theo phân khúc
                </h1>
                <p className="text-[14px] text-[var(--text-secondary)] mt-1">
                  Thử gợi ý cho người dùng mới chưa có lịch sử hoặc tra cứu người dùng có sẵn trong MovieLens
                </p>
              </div>
              <div className="inline-flex p-1 rounded-[10px] bg-[var(--raised)] border border-[var(--border)] shrink-0 self-start">
                <button
                  type="button"
                  onClick={() => {
                    setRecommendMode("coldstart");
                    if (submittedFavIds.length > 0) {
                      setNewReleasesPersonalMode("personal");
                      setNewReleasesClusterId(coldStartResult ? coldStartResult.predicted_cluster : null);
                    } else if (newReleasesPersonalMode === "user") {
                      setNewReleasesPersonalMode("cluster");
                      setNewReleasesClusterId(coldStartResult ? coldStartResult.predicted_cluster : null);
                    }
                  }}
                  className={`h-8 px-3 rounded-[6px] text-[13px] font-medium transition-colors duration-150 ${
                    recommendMode === "coldstart"
                      ? "bg-[var(--surface)] text-[var(--text-primary)] border border-[var(--border)]"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Người dùng mới
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setRecommendMode("sample");
                    if (inspectedUserId !== null) {
                      setNewReleasesPersonalMode("user");
                      setNewReleasesClusterId(sampleCluster ? sampleCluster.cluster : null);
                    } else if (newReleasesPersonalMode === "personal") {
                      setNewReleasesPersonalMode("cluster");
                      setNewReleasesClusterId(sampleCluster ? sampleCluster.cluster : null);
                    }
                  }}
                  className={`h-8 px-3 rounded-[6px] text-[13px] font-medium transition-colors duration-150 ${
                    recommendMode === "sample"
                      ? "bg-[var(--surface)] text-[var(--text-primary)] border border-[var(--border)]"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Người dùng hiện có
                </button>
              </div>
            </div>

            {recommendMode === "coldstart" ? (
              <div className="space-y-5">
                <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-4">
                  <div>
                    <h2 className="text-[15px] font-medium text-[var(--text-primary)]">Chọn phim yêu thích</h2>
                    <p className="text-[13px] text-[var(--text-muted)] mt-0.5">
                      Hệ thống tính vector thể loại, ánh xạ vào cụm khán giả gần nhất và trả về top 10 gợi ý
                    </p>
                  </div>

                  <div ref={searchBoxRef} className="relative">
                    <div className="relative">
                      <input
                        id="coldstart-movie-search"
                        name="searchQuery"
                        aria-label="Tìm phim theo tên"
                        type="text"
                        value={searchQuery}
                        onFocus={() => setSearchFocused(true)}
                        onKeyDown={(e) => {
                          if (e.key === "Escape") setSearchFocused(false);
                        }}
                        onChange={(e) => handleSearchMovie(e.target.value)}
                        placeholder="Tìm phim MovieLens hoặc phim Việt / chiếu rạp (Matrix, Your Name, Mai, Chiikawa...)"
                        className={`${inputClass} pr-9`}
                      />
                      {searchQuery && (
                        <button
                          type="button"
                          onClick={() => handleSearchMovie("")}
                          aria-label="Xóa từ khóa tìm kiếm"
                          className="absolute right-2 top-1/2 -translate-y-1/2 w-6 h-6 rounded-[6px] flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--raised)] transition-colors duration-150"
                        >
                          <CloseIcon />
                        </button>
                      )}
                    </div>
                    {searchFocused && searchQuery.trim().length > 0 && (
                      <div className="absolute left-0 right-0 top-full mt-1.5 z-30 border border-[var(--border-strong)] rounded-[10px] shadow-lg bg-[var(--surface)] overflow-hidden">
                        {searching && searchResults.length === 0 ? (
                          <p className="px-3.5 py-3 text-[12px] text-[var(--text-muted)]">Đang tìm kiếm...</p>
                        ) : !searching && searchResults.length === 0 ? (
                          <p className="px-3.5 py-3 text-[12px] text-[var(--text-muted)]">Không tìm thấy phim phù hợp.</p>
                        ) : (
                          <div className="divide-y divide-[var(--border)] max-h-72 overflow-y-auto">
                            {searchResults.map((m) => {
                              const isSelected = selectedMovies.some((s) => s.movie_id === m.movie_id);
                              const parsed = parseMovieTitle(m.title);
                              const subtitleTitle = (m.english_title || m.original_title || "").trim();
                              const showSubtitle =
                                Boolean(subtitleTitle) &&
                                subtitleTitle.toLowerCase() !== parsed.cleanTitle.trim().toLowerCase();
                              return (
                                <button
                                  key={m.movie_id}
                                  type="button"
                                  onClick={() => handleToggleMovie(m)}
                                  className={`w-full text-left px-3 py-2 text-[13px] flex justify-between items-center gap-3 transition-colors duration-150 ${
                                    isSelected ? "bg-[var(--accent-soft)] text-[var(--text-primary)]" : "hover:bg-[var(--raised)]"
                                  }`}
                                >
                                  <div className="flex items-center gap-2.5 min-w-0 flex-1">
                                    <div className="w-8 h-11 rounded-[4px] overflow-hidden border border-[var(--border)] bg-[var(--raised)] shrink-0 flex items-center justify-center text-[10px] font-mono text-[var(--text-muted)]">
                                      {m.poster_url ? (
                                        // eslint-disable-next-line @next/next/no-img-element
                                        <img
                                          src={m.poster_url}
                                          alt={parsed.cleanTitle}
                                          className="w-full h-full object-cover"
                                          loading="lazy"
                                        />
                                      ) : (
                                        <span>{parsed.cleanTitle.slice(0, 2).toUpperCase()}</span>
                                      )}
                                    </div>
                                    <div className="min-w-0 flex-1">
                                      <div className="flex items-center gap-1.5 min-w-0">
                                        <span className="font-medium truncate">{formatDisplayTitle(m.title)}</span>
                                        {m.release_tag && (
                                          <span
                                            className={`px-1.5 py-0.5 text-[10px] rounded-[4px] font-medium shrink-0 ${
                                              m.release_tag === "Đang chiếu"
                                                ? "bg-[var(--positive-soft)] text-[var(--positive)]"
                                                : "bg-[var(--accent-soft)] text-[var(--accent)]"
                                            }`}
                                          >
                                            {m.release_tag}
                                          </span>
                                        )}
                                        {!m.release_tag && m.source === "tmdb" && (
                                          <span className="px-1.5 py-0.5 text-[10px] rounded-[4px] bg-[var(--raised)] text-[var(--text-muted)] border border-[var(--border)] shrink-0">
                                            {m.is_vietnamese ? "Phim Việt" : "TMDB"}
                                          </span>
                                        )}
                                      </div>
                                      {showSubtitle && (
                                        <div className="text-[11px] text-[var(--text-muted)] truncate mt-0.5">
                                          ({subtitleTitle})
                                        </div>
                                      )}
                                      <div className="text-[11px] text-[var(--text-muted)] truncate">{m.genres}</div>
                                    </div>
                                  </div>
                                  <span className="text-[12px] font-medium text-[var(--accent)] shrink-0">
                                    {isSelected ? "Đã chọn" : "+ Chọn"}
                                  </span>
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  <div>
                    <span className="text-[12px] text-[var(--text-muted)] block mb-2">
                      Chọn nhanh phim kinh điển MovieLens, phim Việt và anime
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {QUICK_MOVIES.map((m) => {
                        const isSelected = selectedMovies.some((s) => s.movie_id === m.movie_id);
                        return (
                          <button
                            key={m.movie_id}
                            type="button"
                            onClick={() => handleToggleMovie(m)}
                            className={`h-8 px-3 rounded-[6px] text-[12px] border transition-colors duration-150 inline-flex items-center gap-1.5 ${
                              isSelected
                                ? "bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40 font-medium"
                                : "bg-[var(--bg)] text-[var(--text-secondary)] border-[var(--border)] hover:bg-[var(--raised)]"
                            }`}
                          >
                            <span>{formatDisplayTitle(m.title)}</span>
                            {m.source === "tmdb" && (
                              <span className="text-[10px] px-1 py-0.2 rounded-[3px] bg-[var(--raised)] text-[var(--text-muted)] border border-[var(--border)]">
                                {m.is_vietnamese ? "VN" : "TMDB"}
                              </span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="p-3.5 rounded-[10px] bg-[var(--bg)] border border-[var(--border)] space-y-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[12px] font-medium text-[var(--text-secondary)]">
                        Phim đã chọn{" "}
                        <span className="font-mono tabular-nums text-[var(--text-primary)]">
                          ({selectedMovies.length})
                        </span>
                      </span>
                      {selectedMovies.length > 0 && (
                        <button
                          type="button"
                          onClick={() => {
                            setSelectedMovies([]);
                            setColdStartResult(null);
                            setColdStartK(10);
                            setSubmittedFavIds([]);
                            setNewReleasesPersonalMode("cluster");
                            setNewReleasesClusterId(null);
                          }}
                          className="text-[12px] text-[var(--text-muted)] hover:text-[var(--negative)] transition-colors duration-150"
                        >
                          Xóa tất cả
                        </button>
                      )}
                    </div>
                    {selectedMovies.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5">
                        {selectedMovies.map((m) => {
                          const display = formatDisplayTitle(m.title);
                          return (
                            <span
                              key={m.movie_id}
                              className="inline-flex items-center gap-1.5 h-8 pl-2.5 pr-1.5 rounded-[6px] text-[12px] bg-[var(--surface)] text-[var(--text-primary)] border border-[var(--border-strong)]"
                            >
                              <span>{display}</span>
                              <button
                                type="button"
                                onClick={() => handleToggleMovie(m)}
                                aria-label={`Bỏ chọn ${display}`}
                                title={`Bỏ chọn ${display}`}
                                className="w-5 h-5 rounded-[4px] inline-flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--negative)] hover:bg-[var(--raised)] transition-colors duration-150"
                              >
                                <CloseIcon className="w-3 h-3" />
                              </button>
                            </span>
                          );
                        })}
                      </div>
                    ) : (
                      <p className="text-[12px] text-[var(--text-muted)]">
                        Chưa chọn phim nào. Nhập tên phim ở ô tìm kiếm hoặc chọn nhanh từ danh sách bên trên.
                      </p>
                    )}
                  </div>

                  <div className="flex flex-col sm:flex-row justify-between items-stretch sm:items-end gap-3 pt-4 border-t border-[var(--border)]">
                    <div className="w-full sm:w-60">
                      <label htmlFor="coldstart-model" className="block text-[12px] text-[var(--text-secondary)] mb-1.5">
                        Mô hình gợi ý MovieLens
                      </label>
                      <select
                        id="coldstart-model"
                        name="coldStartModel"
                        value={coldStartModel}
                        onChange={(e) => setColdStartModel(e.target.value)}
                        className={inputClass}
                      >
                        <option value="cluster">Cluster-Aware MF</option>
                        <option value="cluster_popularity">ClusterPop</option>
                        <option value="mf">Global MF</option>
                        <option value="most_popular">MostPop</option>
                        <option value="baseline">Baseline</option>
                      </select>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleSubmitColdStart(10, false)}
                      disabled={selectedMovies.length === 0 || loadingColdStart}
                      className={primaryBtnClass}
                    >
                      {loadingColdStart ? "Đang tính toán..." : "Nhận gợi ý phim"}
                    </button>
                  </div>
                </div>

                {coldStartError && (
                  <div className="p-3.5 rounded-[10px] border border-[var(--negative)]/30 bg-[var(--negative)]/10 text-[13px] text-[var(--negative)]">
                    {coldStartError}
                  </div>
                )}

                {coldStartResult && (
                  <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-4">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-4 border-b border-[var(--border)]">
                      <div>
                        <span className="text-[12px] text-[var(--text-muted)] block">
                          Phim kinh điển MovieLens 1M (Collaborative / Matrix Factorization)
                        </span>
                        <span className="text-[15px] font-medium text-[var(--text-primary)] inline-flex items-center gap-2 mt-0.5">
                          <span
                            className="w-2.5 h-2.5 rounded-full"
                            style={{ backgroundColor: CLUSTER_COLORS[coldStartResult.predicted_cluster] || accentColor }}
                          />
                          Cụm #{coldStartResult.predicted_cluster}: {coldStartResult.cluster_description}
                        </span>
                      </div>
                      <div className="flex items-center gap-3 text-[11px] text-[var(--text-muted)] flex-wrap">
                        <span className="font-mono text-[12px] text-[var(--text-secondary)]">
                          {MODEL_DISPLAY_NAMES[coldStartResult.model || coldStartModel] || coldStartModel} ·{" "}
                          {coldStartResult.recommendations.length} phim
                        </span>
                        <span className="inline-flex items-center gap-1">
                          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: getRatingColor(4.6, isDark) }} />
                          ≥ 4.5
                        </span>
                        <span className="inline-flex items-center gap-1">
                          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: getRatingColor(4.2, isDark) }} />
                          4.0 – 4.49
                        </span>
                        <span className="inline-flex items-center gap-1">
                          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: getRatingColor(3.5, isDark) }} />
                          3.0 – 3.99
                        </span>
                        <span className="inline-flex items-center gap-1">
                          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: getRatingColor(2.5, isDark) }} />
                          &lt; 3.0
                        </span>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      {coldStartResult.recommendations.map((item, idx) => {
                        const parsed = parseMovieTitle(item.title);
                        const isRuleReason = Boolean(item.reason && item.reason.includes("Luật kết hợp"));
                        const ratingPct =
                          item.predicted_rating !== undefined
                            ? Math.min(100, Math.max(0, (item.predicted_rating / 5) * 100))
                            : 0;
                        const ratingColor =
                          item.predicted_rating !== undefined
                            ? getRatingColor(item.predicted_rating, isDark)
                            : accentColor;
                        return (
                          <div
                            key={item.movie_id}
                            className="p-3 rounded-[10px] border border-[var(--border)] bg-[var(--bg)] hover:border-[var(--border-strong)] transition-colors duration-150 flex gap-3"
                          >
                            <MoviePoster
                              title={item.title}
                              genres={item.genres}
                              rank={idx + 1}
                              posterUrl={item.poster_url}
                            />
                            <div className="min-w-0 flex-1 flex flex-col justify-between gap-2">
                              <div>
                                <div className="flex items-start justify-between gap-2">
                                  <span className="text-[14px] font-medium text-[var(--text-primary)] leading-snug line-clamp-2">
                                    {parsed.cleanTitle}
                                    {parsed.year && (
                                      <span className="font-mono text-[12px] font-normal text-[var(--text-muted)] ml-1.5">
                                        {parsed.year}
                                      </span>
                                    )}
                                  </span>
                                  {item.predicted_rating !== undefined && (
                                    <span
                                      className="inline-flex items-center gap-1 font-mono tabular-nums text-[12px] font-medium shrink-0"
                                      style={{ color: ratingColor }}
                                    >
                                      <StarIcon />
                                      {item.predicted_rating.toFixed(2)} / 5
                                    </span>
                                  )}
                                </div>
                                <div className="flex flex-wrap gap-1 mt-1.5">
                                  {splitGenres(item.genres).map((g) => (
                                    <span
                                      key={g}
                                      className="px-1.5 py-0.5 text-[11px] rounded-[4px] bg-[var(--raised)] text-[var(--text-secondary)] border border-[var(--border)]"
                                    >
                                      {g}
                                    </span>
                                  ))}
                                </div>
                                {item.predicted_rating !== undefined && (
                                  <div className="w-full h-1.5 bg-[var(--raised)] rounded-[2px] overflow-hidden mt-2">
                                    <div className="h-full" style={{ width: `${ratingPct}%`, backgroundColor: ratingColor }} />
                                  </div>
                                )}
                              </div>
                              <div
                                className={`text-[12px] px-2.5 py-1.5 rounded-[6px] border-l-2 leading-snug ${
                                  isRuleReason
                                    ? "border-[var(--positive)] bg-[var(--positive-soft)] text-[var(--text-primary)]"
                                    : "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text-primary)]"
                                }`}
                              >
                                {formatReasonText(item.reason) || "Đề xuất theo phân khúc người xem"}
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {coldStartK < 50 && coldStartResult.recommendations.length >= coldStartK && (
                      <div className="pt-2 flex justify-center">
                        <button
                          type="button"
                          onClick={() => handleSubmitColdStart(Math.min(50, coldStartK + 10), true)}
                          disabled={loadingMoreColdStart}
                          className={secondaryBtnClass}
                        >
                          {loadingMoreColdStart ? "Đang tải thêm 10 phim..." : "Xem thêm 10 phim"}
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-5">
                <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-4">
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                    <div>
                      <label htmlFor="sample-user-id" className="block text-[12px] text-[var(--text-secondary)] mb-1.5">
                        Mã người dùng từ 1 đến 6,040
                      </label>
                      <input
                        id="sample-user-id"
                        name="sampleUserId"
                        type="number"
                        min={1}
                        max={6040}
                        value={sampleUserId}
                        onChange={(e) => setSampleUserId(Number(e.target.value))}
                        className={`${inputClass} font-mono tabular-nums`}
                      />
                    </div>
                    <div>
                      <label htmlFor="sample-model" className="block text-[12px] text-[var(--text-secondary)] mb-1.5">Mô hình gợi ý</label>
                      <select
                        id="sample-model"
                        name="selectedModel"
                        value={selectedModel}
                        onChange={(e) => setSelectedModel(e.target.value)}
                        className={inputClass}
                      >
                        <option value="cluster_popularity">ClusterPop (NDCG@10 cao nhất)</option>
                        <option value="cluster">Cluster-Aware MF</option>
                        <option value="cluster_bias_mf">ClusterBias MF</option>
                        <option value="mf">Global MF</option>
                        <option value="itemcf">Item-CF</option>
                        <option value="ncf">NCF (PyTorch)</option>
                        <option value="most_popular">MostPop</option>
                        <option value="baseline">Baseline</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="sample-top-k" className="block text-[12px] text-[var(--text-secondary)] mb-1.5">Số lượng top-k</label>
                      <input
                        id="sample-top-k"
                        name="topK"
                        type="number"
                        min={1}
                        max={50}
                        value={topK}
                        onChange={(e) => setTopK(Number(e.target.value))}
                        className={`${inputClass} font-mono tabular-nums`}
                      />
                    </div>
                    <div className="flex items-end">
                      <button
                        type="button"
                        onClick={() => handleInspectSampleUser(sampleUserId)}
                        disabled={loadingSample}
                        className={`${primaryBtnClass} w-full`}
                      >
                        {loadingSample ? "Đang tải..." : "Xem gợi ý"}
                      </button>
                    </div>
                  </div>

                  <div className="flex items-center gap-1.5 flex-wrap pt-2 border-t border-[var(--border)]">
                    <span className="text-[12px] text-[var(--text-muted)] mr-1">Người dùng mẫu:</span>
                    {[1, 10, 42, 100, 500].map((uid) => (
                      <button
                        key={uid}
                        type="button"
                        onClick={() => handleInspectSampleUser(uid)}
                        className={`h-7 px-2.5 text-[12px] font-mono tabular-nums rounded-[6px] border transition-colors duration-150 ${
                          sampleUserId === uid
                            ? "bg-[var(--raised)] text-[var(--text-primary)] border-[var(--border-strong)]"
                            : "bg-[var(--bg)] text-[var(--text-secondary)] border-[var(--border)] hover:bg-[var(--raised)]"
                        }`}
                      >
                        #{uid}
                      </button>
                    ))}
                  </div>
                </div>

                {sampleError && (
                  <div className="p-3.5 rounded-[10px] border border-[var(--negative)]/30 bg-[var(--negative)]/10 text-[13px] text-[var(--negative)]">
                    {sampleError}
                  </div>
                )}

                {sampleCluster && (
                  <div className="bg-[var(--surface)] px-5 py-3.5 rounded-[12px] border border-[var(--border)] flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2 text-[13px]">
                    <div className="text-[var(--text-secondary)]">
                      <span className="font-medium text-[var(--text-primary)]">
                        Người dùng <span className="font-mono">#{sampleCluster.user_id}</span>
                      </span>{" "}
                      ({sampleCluster.demographics.gender === "M" ? "Nam" : "Nữ"},{" "}
                      {sampleCluster.demographics.age_desc || "Chưa rõ"},{" "}
                      {sampleCluster.demographics.occupation_desc || "Khác"})
                    </div>
                    <div className="inline-flex items-center gap-2 font-medium text-[var(--text-primary)]">
                      <span
                        className="w-2 h-2 rounded-full"
                        style={{ backgroundColor: CLUSTER_COLORS[sampleCluster.cluster] || accentColor }}
                      />
                      Cụm #{sampleCluster.cluster}: {sampleCluster.cluster_description}
                    </div>
                  </div>
                )}

                {sampleHistory && sampleHistory.top_movies.length > 0 && (
                  <div className="bg-[var(--surface)] p-4 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-3">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                      <div>
                        <h2 className="text-[14px] font-medium text-[var(--text-primary)]">
                          Lịch sử đánh giá cao của người dùng <span className="font-mono">#{sampleHistory.user_id}</span>
                        </h2>
                        <p className="text-[12px] text-[var(--text-muted)] mt-0.5">
                          Đã đánh giá <span className="font-mono tabular-nums">{sampleHistory.total_rated}</span> phim (
                          <span className="font-mono tabular-nums">{sampleHistory.liked_count}</span> phim từ 4 sao trở lên)
                          {sampleHistory.top_genres.length > 0
                            ? ` · Thể loại nổi bật: ${sampleHistory.top_genres.join(", ")}`
                            : ""}
                        </p>
                      </div>
                      {sampleExcludedCount > 0 && (
                        <span className="text-[11px] px-2 py-1 rounded-[6px] bg-[var(--raised)] text-[var(--text-secondary)] border border-[var(--border)] shrink-0">
                          Đã loại {sampleExcludedCount} phim đã xem khỏi gợi ý
                        </span>
                      )}
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
                      {sampleHistory.top_movies.map((m) => {
                        const parsed = parseMovieTitle(m.title);
                        return (
                          <div
                            key={m.movie_id}
                            className="px-2.5 py-2 rounded-[8px] border border-[var(--border)] bg-[var(--bg)] flex flex-col justify-between gap-1"
                          >
                            <div className="flex items-start justify-between gap-2">
                              <span className="text-[12px] font-medium text-[var(--text-primary)] line-clamp-1">
                                {parsed.cleanTitle}
                                {parsed.year ? (
                                  <span className="font-mono text-[11px] font-normal text-[var(--text-muted)] ml-1">
                                    {parsed.year}
                                  </span>
                                ) : null}
                              </span>
                              <span
                                className="inline-flex items-center gap-0.5 font-mono tabular-nums text-[11px] font-medium shrink-0"
                                style={{ color: getRatingColor(m.rating, isDark) }}
                              >
                                <StarIcon />
                                {m.rating.toFixed(0)}
                              </span>
                            </div>
                            <span className="text-[11px] text-[var(--text-muted)] truncate">
                              {splitGenres(m.genres).slice(0, 3).join(", ")}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {sampleRecs.length > 0 && (
                  <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-4">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                      <div className="flex items-baseline gap-2.5 flex-wrap">
                        <h2 className="text-[15px] font-medium text-[var(--text-primary)]">
                          Danh sách đề xuất MovieLens · {sampleRecs.length} phim
                        </h2>
                        <span className="font-mono text-[12px] text-[var(--text-muted)]">
                          {MODEL_DISPLAY_NAMES[sampleRecModel] || sampleRecModel}
                        </span>
                      </div>
                      <div className="flex items-center gap-3 text-[11px] text-[var(--text-muted)] flex-wrap">
                        <span className="inline-flex items-center gap-1">
                          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: getRatingColor(4.6, isDark) }} />
                          ≥ 4.5
                        </span>
                        <span className="inline-flex items-center gap-1">
                          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: getRatingColor(4.2, isDark) }} />
                          4.0 – 4.49
                        </span>
                        <span className="inline-flex items-center gap-1">
                          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: getRatingColor(3.5, isDark) }} />
                          3.0 – 3.99
                        </span>
                        <span className="inline-flex items-center gap-1">
                          <span className="w-2 h-2 rounded-full" style={{ backgroundColor: getRatingColor(2.5, isDark) }} />
                          &lt; 3.0
                        </span>
                      </div>
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      {sampleRecs.map((item, idx) => {
                        const parsed = parseMovieTitle(item.title);
                        const isRuleReason = Boolean(item.reason && item.reason.includes("Luật kết hợp"));
                        const ratingPct =
                          item.predicted_rating !== undefined
                            ? Math.min(100, Math.max(0, (item.predicted_rating / 5) * 100))
                            : 0;
                        const ratingColor =
                          item.predicted_rating !== undefined
                            ? getRatingColor(item.predicted_rating, isDark)
                            : accentColor;
                        return (
                          <div
                            key={item.movie_id}
                            className="p-3 rounded-[10px] border border-[var(--border)] bg-[var(--bg)] hover:border-[var(--border-strong)] transition-colors duration-150 flex gap-3"
                          >
                            <MoviePoster
                              title={item.title}
                              genres={item.genres}
                              rank={idx + 1}
                              posterUrl={item.poster_url}
                            />
                            <div className="min-w-0 flex-1 flex flex-col justify-between gap-2">
                              <div>
                                <div className="flex items-start justify-between gap-2">
                                  <span className="text-[14px] font-medium text-[var(--text-primary)] leading-snug line-clamp-2">
                                    {parsed.cleanTitle}
                                    {parsed.year && (
                                      <span className="font-mono text-[12px] font-normal text-[var(--text-muted)] ml-1.5">
                                        {parsed.year}
                                      </span>
                                    )}
                                  </span>
                                  {item.predicted_rating !== undefined && (
                                    <span
                                      className="inline-flex items-center gap-1 font-mono tabular-nums text-[12px] font-medium shrink-0"
                                      style={{ color: ratingColor }}
                                    >
                                      <StarIcon />
                                      {item.predicted_rating.toFixed(2)} / 5
                                    </span>
                                  )}
                                </div>
                                <div className="flex flex-wrap gap-1 mt-1.5">
                                  {splitGenres(item.genres).map((g) => (
                                    <span
                                      key={g}
                                      className="px-1.5 py-0.5 text-[11px] rounded-[4px] bg-[var(--raised)] text-[var(--text-secondary)] border border-[var(--border)]"
                                    >
                                      {g}
                                    </span>
                                  ))}
                                </div>
                                {item.predicted_rating !== undefined && (
                                  <div className="w-full h-1.5 bg-[var(--raised)] rounded-[2px] overflow-hidden mt-2">
                                    <div className="h-full" style={{ width: `${ratingPct}%`, backgroundColor: ratingColor }} />
                                  </div>
                                )}
                              </div>
                              <div
                                className={`text-[12px] px-2.5 py-1.5 rounded-[6px] border-l-2 leading-snug ${
                                  isRuleReason
                                    ? "border-[var(--positive)] bg-[var(--positive-soft)] text-[var(--text-primary)]"
                                    : "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text-primary)]"
                                }`}
                              >
                                {formatReasonText(item.reason) || `Mô hình ${MODEL_DISPLAY_NAMES[sampleRecModel] || sampleRecModel}`}
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {sampleRecs.length < 50 && sampleRecs.length >= sampleRequestedK && (
                      <div className="pt-2 flex justify-center">
                        <button
                          type="button"
                          onClick={() =>
                            handleInspectSampleUser(
                              inspectedUserId ?? sampleUserId,
                              Math.min(50, sampleRecs.length + 10),
                              true
                            )
                          }
                          disabled={loadingMoreSample}
                          className={secondaryBtnClass}
                        >
                          {loadingMoreSample ? "Đang tải thêm 10 phim..." : "Xem thêm 10 phim"}
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* KHỐI PHIM HIỆN ĐẠI, PHIM VIỆT & PHIM CHIẾU RẠP (TMDB CONTENT-BASED OFFLINE) */}
            <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-4">
              <div className="flex flex-col md:flex-row md:items-start justify-between gap-3 pb-4 border-b border-[var(--border)]">
                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <h2 className="text-[15px] font-medium text-[var(--text-primary)]">
                      Phim hiện đại, phim Việt và phim chiếu rạp (TMDB Content-Based)
                    </h2>
                    {newReleasesData?.personalized ? (
                      <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-[6px] text-[12px] font-medium bg-[var(--positive-soft)] text-[var(--positive)] border border-[var(--positive)]/30">
                        {newReleasesPersonalMode === "user" && inspectedUserId !== null
                          ? `Cá nhân hóa theo hồ sơ #${inspectedUserId}`
                          : `Cá nhân hóa theo ${newReleasesData.n_favorites_used || submittedFavIds.length} phim đã chọn`}
                      </span>
                    ) : newReleasesClusterId !== null ? (
                      <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-[6px] text-[12px] font-medium bg-[var(--raised)] text-[var(--text-primary)] border border-[var(--border)]">
                        <span
                          className="w-2 h-2 rounded-full"
                          style={{ backgroundColor: CLUSTER_COLORS[newReleasesClusterId] || accentColor }}
                        />
                        Cụm #{newReleasesClusterId}
                      </span>
                    ) : (
                      <span className="px-2 py-0.5 rounded-[6px] text-[12px] bg-[var(--raised)] text-[var(--text-secondary)] border border-[var(--border)]">
                        Hồ sơ toàn cục
                      </span>
                    )}
                  </div>
                  <p className="text-[13px] text-[var(--text-muted)] mt-1">
                    {newReleasesData?.personalized
                      ? "Xếp hạng toàn bộ danh mục TMDB theo gu cá nhân kết hợp tâm cụm (thể loại IDF, ngôn ngữ gốc, nội dung TF-IDF, điểm TMDB chuẩn hóa Bayesian và luật thể loại)."
                      : "Xếp hạng phim Việt và phim chiếu rạp theo độ tương đồng cosine với tâm cụm thể loại kết hợp điểm TMDB chuẩn hóa Bayesian."}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                  {(
                    [
                      { key: "all", label: "Tất cả" },
                      { key: "now_showing", label: "Đang chiếu" },
                      { key: "coming_soon", label: "Sắp chiếu" },
                      { key: "vn", label: "Phim Việt" },
                    ] as const
                  ).map((cat) => (
                    <button
                      key={cat.key}
                      type="button"
                      onClick={() => setNewReleasesCategory(cat.key)}
                      className={`h-8 px-3 rounded-[6px] text-[12px] font-medium border transition-colors duration-150 whitespace-nowrap ${
                        newReleasesCategory === cat.key
                          ? "bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40"
                          : "bg-[var(--bg)] text-[var(--text-secondary)] border-[var(--border)] hover:bg-[var(--raised)]"
                      }`}
                    >
                      {cat.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-[12px]">
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="text-[var(--text-muted)] mr-1">Chế độ lọc:</span>
                  {submittedFavIds.length > 0 && recommendMode === "coldstart" && (
                    <button
                      type="button"
                      onClick={() => {
                        setNewReleasesPersonalMode("personal");
                        if (coldStartResult) {
                          setNewReleasesClusterId(coldStartResult.predicted_cluster);
                        }
                      }}
                      className={`h-7 px-2.5 rounded-[6px] border transition-colors duration-150 ${
                        newReleasesPersonalMode === "personal"
                          ? "bg-[var(--positive-soft)] text-[var(--positive)] border-[var(--positive)]/40 font-medium"
                          : "bg-[var(--bg)] text-[var(--text-secondary)] border-[var(--border)] hover:bg-[var(--raised)]"
                      }`}
                    >
                      Theo gu đã chọn
                    </button>
                  )}
                  {inspectedUserId !== null && recommendMode === "sample" && (
                    <button
                      type="button"
                      onClick={() => {
                        setNewReleasesPersonalMode("user");
                        if (sampleCluster) {
                          setNewReleasesClusterId(sampleCluster.cluster);
                        }
                      }}
                      className={`h-7 px-2.5 rounded-[6px] border transition-colors duration-150 ${
                        newReleasesPersonalMode === "user"
                          ? "bg-[var(--positive-soft)] text-[var(--positive)] border-[var(--positive)]/40 font-medium"
                          : "bg-[var(--bg)] text-[var(--text-secondary)] border-[var(--border)] hover:bg-[var(--raised)]"
                      }`}
                    >
                      Theo hồ sơ #{inspectedUserId}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      setNewReleasesPersonalMode("cluster");
                      setNewReleasesClusterId(null);
                    }}
                    className={`h-7 px-2.5 rounded-[6px] border transition-colors duration-150 ${
                      newReleasesPersonalMode === "cluster" && newReleasesClusterId === null
                        ? "bg-[var(--raised)] text-[var(--text-primary)] border-[var(--border-strong)] font-medium"
                        : "bg-[var(--bg)] text-[var(--text-secondary)] border-[var(--border)] hover:bg-[var(--raised)]"
                    }`}
                  >
                    Toàn bộ
                  </button>
                  {[0, 1, 2, 3, 4].map((cid) => (
                    <button
                      key={cid}
                      type="button"
                      onClick={() => {
                        setNewReleasesPersonalMode("cluster");
                        setNewReleasesClusterId(cid);
                      }}
                      className={`h-7 px-2.5 rounded-[6px] border transition-colors duration-150 inline-flex items-center gap-1.5 ${
                        newReleasesPersonalMode === "cluster" && newReleasesClusterId === cid
                          ? "bg-[var(--raised)] text-[var(--text-primary)] border-[var(--border-strong)] font-medium"
                          : "bg-[var(--bg)] text-[var(--text-secondary)] border-[var(--border)] hover:bg-[var(--raised)]"
                      }`}
                    >
                      <span
                        className="w-2 h-2 rounded-full"
                        style={{ backgroundColor: CLUSTER_COLORS[cid] || accentColor }}
                      />
                      Cụm #{cid}
                    </button>
                  ))}
                </div>
                {newReleasesData && (
                  <span className="text-[var(--text-muted)] font-mono tabular-nums">
                    {newReleasesData.recommendations.length} / {formatNumber(newReleasesData.total_candidates)} phim
                    {newReleasesData.fetched_at
                      ? ` · Cập nhật ${newReleasesData.fetched_at.slice(8, 10)}/${newReleasesData.fetched_at.slice(5, 7)}/${newReleasesData.fetched_at.slice(0, 4)}`
                      : ""}
                  </span>
                )}
              </div>

              {loadingNewReleases ? (
                <div className="text-center py-8 text-[13px] text-[var(--text-muted)]">
                  Đang tải danh sách phim hiện đại và phim chiếu rạp...
                </div>
              ) : newReleasesData && newReleasesData.recommendations.length > 0 ? (
                <>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {newReleasesData.recommendations.map((item, idx) => {
                      const parsed = parseMovieTitle(item.title);
                      const releaseYear = parsed.year || (item.release_date ? item.release_date.slice(0, 4) : "");
                      const cosinePct = Math.round(item.cosine_score * 100);
                      const displaySubTitle = (item.english_title || item.original_title || "").trim();
                      const showOriginal =
                        Boolean(displaySubTitle) &&
                        displaySubTitle.toLowerCase() !== parsed.cleanTitle.trim().toLowerCase();
                      const isRuleReason = Boolean(
                        item.reason && (item.reason.includes("Luật thể loại") || item.reason.includes("Luật kết hợp"))
                      );
                      return (
                        <div
                          key={item.movie_id}
                          className="p-3 rounded-[10px] border border-[var(--border)] bg-[var(--bg)] hover:border-[var(--border-strong)] transition-colors duration-150 flex gap-3"
                        >
                          <MoviePoster
                            title={item.title}
                            genres={item.genres}
                            rank={idx + 1}
                            posterUrl={item.poster_url}
                          />
                          <div className="min-w-0 flex-1 flex flex-col justify-between gap-2">
                            <div>
                              <div className="flex items-start justify-between gap-2">
                                <div className="min-w-0">
                                  <span className="text-[14px] font-medium text-[var(--text-primary)] leading-snug line-clamp-2">
                                    {parsed.cleanTitle}
                                    {releaseYear && (
                                      <span className="font-mono text-[12px] font-normal text-[var(--text-muted)] ml-1.5">
                                        {releaseYear}
                                      </span>
                                    )}
                                  </span>
                                  {showOriginal && (
                                    <span className="block text-[11px] text-[var(--text-muted)] truncate mt-0.5">
                                      ({displaySubTitle})
                                    </span>
                                  )}
                                </div>
                                <div className="flex flex-col items-end gap-1 shrink-0">
                                  {item.release_tag && (
                                    <span
                                      className={`px-2 py-0.5 text-[11px] rounded-[4px] font-medium whitespace-nowrap ${
                                        item.release_tag === "Đang chiếu"
                                          ? "bg-[var(--positive-soft)] text-[var(--positive)]"
                                          : "bg-[var(--accent-soft)] text-[var(--accent)]"
                                      }`}
                                    >
                                      {item.release_tag}
                                    </span>
                                  )}
                                  {item.vote_count > 0 && (
                                    <span className="inline-flex items-center gap-1 font-mono tabular-nums text-[12px] font-medium text-[var(--text-secondary)]">
                                      <StarIcon />
                                      {item.vote_average.toFixed(1)} / 10
                                    </span>
                                  )}
                                </div>
                              </div>

                              <div className="flex flex-wrap gap-1 mt-1.5">
                                {item.is_vietnamese && (
                                  <span className="px-1.5 py-0.5 text-[11px] rounded-[4px] bg-[var(--accent-soft)] text-[var(--accent)] font-medium">
                                    Phim Việt
                                  </span>
                                )}
                                {splitGenres(item.genres).map((g) => (
                                  <span
                                    key={g}
                                    className="px-1.5 py-0.5 text-[11px] rounded-[4px] bg-[var(--raised)] text-[var(--text-secondary)] border border-[var(--border)]"
                                  >
                                    {g}
                                  </span>
                                ))}
                              </div>

                              <div className="flex items-center gap-2 mt-2">
                                <div className="flex-1 h-1.5 bg-[var(--raised)] rounded-[2px] overflow-hidden">
                                  <div
                                    className="h-full"
                                    style={{
                                      width: `${Math.min(100, Math.max(0, cosinePct))}%`,
                                      backgroundColor:
                                        newReleasesClusterId !== null
                                          ? CLUSTER_COLORS[newReleasesClusterId] || accentColor
                                          : accentColor,
                                    }}
                                  />
                                </div>
                                <span className="font-mono tabular-nums text-[11px] text-[var(--text-muted)] shrink-0">
                                  Khớp {cosinePct}%
                                </span>
                              </div>
                            </div>

                            <div
                              className={`text-[12px] px-2.5 py-1.5 rounded-[6px] border-l-2 leading-snug ${
                                isRuleReason
                                  ? "border-[var(--positive)] bg-[var(--positive-soft)] text-[var(--text-primary)]"
                                  : "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text-primary)]"
                              }`}
                            >
                              {formatReasonText(item.reason)}
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {newReleasesK < 50 && newReleasesData.recommendations.length < newReleasesData.total_candidates && (
                    <div className="pt-2 flex justify-center">
                      <button
                        type="button"
                        onClick={() =>
                          handleFetchNewReleases(
                            newReleasesClusterId,
                            newReleasesCategory,
                            Math.min(50, newReleasesK + 10),
                            true
                          )
                        }
                        disabled={loadingMoreNewReleases}
                        className={secondaryBtnClass}
                      >
                        {loadingMoreNewReleases ? "Đang tải thêm 10 phim..." : "Xem thêm 10 phim"}
                      </button>
                    </div>
                  )}

                  <div className="pt-3 border-t border-[var(--border)] flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-[11px] text-[var(--text-muted)]">
                    <span>{newReleasesData.tmdb_attribution}</span>
                    {newReleasesData.fetched_at && (
                      <span className="font-mono">
                        Bản chụp offline: {newReleasesData.fetched_at.slice(8, 10)}/{newReleasesData.fetched_at.slice(5, 7)}/
                        {newReleasesData.fetched_at.slice(0, 4)}
                      </span>
                    )}
                  </div>
                </>
              ) : (
                <div className="text-center py-8 text-[13px] text-[var(--text-muted)]">
                  Không có phim phù hợp với bộ lọc hiện tại.
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 5: METRICS */}
        {activeTab === "metrics" && (
          <div className="space-y-6">
            <div>
              <h1 className="text-[24px] font-medium tracking-tight text-[var(--text-primary)]">
                So sánh thực nghiệm 8 mô hình
              </h1>
              <p className="text-[14px] text-[var(--text-secondary)] mt-1">
                Đánh giá trực tiếp trên{" "}
                <span className="font-mono tabular-nums">
                  {metricsData?.meta?.n_eval_users ? formatNumber(metricsData.meta.n_eval_users) : "6,017"}
                </span>{" "}
                người dùng kiểm thử, trung bình ± độ lệch chuẩn qua {metricsData?.meta?.model_seeds?.length ?? 3} seed
              </p>
            </div>

            {metricsWinners && (
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)]">
                  <span className="text-[13px] text-[var(--text-secondary)] block">RMSE thấp nhất</span>
                  <div className="mt-2 flex items-baseline justify-between gap-2">
                    <span className="text-[17px] font-medium text-[var(--text-primary)]">
                      {metricsWinners.bestRmse?.name}
                    </span>
                    <span className="text-[24px] font-medium leading-none tabular-nums text-[var(--accent)]">
                      <span className="font-mono">{metricsWinners.bestRmse?.rmse.toFixed(4)}</span>
                      <span className="text-[12px] font-normal text-[var(--text-muted)] ml-1">điểm</span>
                    </span>
                  </div>
                  <span className="text-[12px] text-[var(--text-muted)] block mt-2">Thang điểm 1–5, thấp hơn tốt hơn</span>
                </div>

                <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)]">
                  <span className="text-[13px] text-[var(--text-secondary)] block">NDCG@10 cao nhất</span>
                  <div className="mt-2 flex items-baseline justify-between gap-2">
                    <span className="text-[17px] font-medium text-[var(--text-primary)]">
                      {metricsWinners.bestNdcg?.name}
                    </span>
                    <span className="text-[24px] font-medium leading-none font-mono tabular-nums text-[var(--text-primary)]">
                      {metricsWinners.bestNdcg?.ndcg10.toFixed(4)}
                      <span className="text-[12px] font-normal text-[var(--text-muted)] ml-1">/ 1</span>
                    </span>
                  </div>
                  <span className="text-[12px] text-[var(--text-muted)] block mt-2">Thang 0–1, cao hơn tốt hơn</span>
                </div>

                <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)]">
                  <span className="text-[13px] text-[var(--text-secondary)] block">Độ bao phủ cao nhất</span>
                  <div className="mt-2 flex items-baseline justify-between gap-2">
                    <span className="text-[17px] font-medium text-[var(--text-primary)]">
                      {metricsWinners.bestCov?.name}
                    </span>
                    <span className="text-[24px] font-medium leading-none font-mono tabular-nums text-[var(--text-primary)]">
                      {metricsWinners.bestCov?.coveragePct.toFixed(2)}%
                    </span>
                  </div>
                  <span className="text-[12px] text-[var(--text-muted)] block mt-2">Tỷ lệ phim được gợi ý trong danh mục</span>
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-3">
                <h2 className="text-[14px] font-medium text-[var(--text-primary)]">RMSE · điểm</h2>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={metricsRows} margin={{ top: 8, right: 12, left: -12, bottom: 28 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} vertical={false} />
                      <XAxis
                        dataKey="name"
                        tick={{ fontSize: 10, fill: axisTickColor }}
                        tickMargin={6}
                        angle={-22}
                        textAnchor="end"
                        interval={0}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis tick={{ fontSize: 10, fill: axisTickColor }} domain={[0.8, "auto"]} axisLine={false} tickLine={false} />
                      <Tooltip
                        contentStyle={tooltipStyle}
                        formatter={(v) => [`${Number(v ?? 0).toFixed(4)} điểm`, "RMSE"]}
                      />
                      <Bar dataKey="rmse" name="RMSE" radius={[4, 4, 0, 0]}>
                        {metricsRows.map((row) => (
                          <Cell
                            key={row.key}
                            fill={MODEL_COLORS[row.key] || accentColor}
                          />
                        ))}
                        <ErrorBar dataKey="rmseStd" width={4} strokeWidth={1.2} stroke={errorStroke} />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-3">
                <h2 className="text-[14px] font-medium text-[var(--text-primary)]">NDCG@10</h2>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={metricsRows} margin={{ top: 8, right: 12, left: -12, bottom: 28 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} vertical={false} />
                      <XAxis
                        dataKey="name"
                        tick={{ fontSize: 10, fill: axisTickColor }}
                        tickMargin={6}
                        angle={-22}
                        textAnchor="end"
                        interval={0}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis tick={{ fontSize: 10, fill: axisTickColor }} axisLine={false} tickLine={false} />
                      <Tooltip
                        contentStyle={tooltipStyle}
                        formatter={(v) => [Number(v ?? 0).toFixed(4), "NDCG@10"]}
                      />
                      <Bar dataKey="ndcg10" name="NDCG@10" radius={[4, 4, 0, 0]}>
                        {metricsRows.map((row) => (
                          <Cell
                            key={row.key}
                            fill={MODEL_COLORS[row.key] || accentColor}
                          />
                        ))}
                        <ErrorBar dataKey="ndcg10Std" width={4} strokeWidth={1.2} stroke={errorStroke} />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-3">
                <h2 className="text-[14px] font-medium text-[var(--text-primary)]">Độ bao phủ · %</h2>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={metricsRows} margin={{ top: 8, right: 12, left: -12, bottom: 28 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} vertical={false} />
                      <XAxis
                        dataKey="name"
                        tick={{ fontSize: 10, fill: axisTickColor }}
                        tickMargin={6}
                        angle={-22}
                        textAnchor="end"
                        interval={0}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis
                        tick={{ fontSize: 10, fill: axisTickColor }}
                        tickFormatter={(v) => `${v}%`}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip
                        contentStyle={tooltipStyle}
                        formatter={(v) => [`${Number(v ?? 0).toFixed(2)}%`, "Độ bao phủ"]}
                      />
                      <Bar dataKey="coveragePct" name="Độ bao phủ" radius={[4, 4, 0, 0]}>
                        {metricsRows.map((row) => (
                          <Cell
                            key={row.key}
                            fill={MODEL_COLORS[row.key] || accentColor}
                          />
                        ))}
                        <ErrorBar dataKey="coverageStdPct" width={4} strokeWidth={1.2} stroke={errorStroke} />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-4">
              <div className="flex justify-between items-baseline">
                <h2 className="text-[15px] font-medium text-[var(--text-primary)]">Bảng chỉ số chi tiết</h2>
                <span className="text-[12px] text-[var(--text-muted)]">Trung bình ± độ lệch chuẩn</span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-[13px] text-left">
                  <thead className="text-[var(--text-muted)] border-b border-[var(--border)]">
                    <tr>
                      <th className="py-2.5 px-3 font-medium">Mô hình</th>
                      <th className="py-2.5 px-3 font-medium text-right whitespace-nowrap">RMSE (điểm)</th>
                      <th className="py-2.5 px-3 font-medium text-right whitespace-nowrap">MAE (điểm)</th>
                      <th className="py-2.5 px-3 font-medium text-right whitespace-nowrap">P@10</th>
                      <th className="py-2.5 px-3 font-medium text-right whitespace-nowrap">R@10</th>
                      <th className="py-2.5 px-3 font-medium text-right whitespace-nowrap">NDCG@10</th>
                      <th className="py-2.5 px-3 font-medium text-right whitespace-nowrap">Độ bao phủ (%)</th>
                      <th className="py-2.5 px-3 font-medium text-right whitespace-nowrap">Độ đa dạng</th>
                      <th className="py-2.5 px-3 font-medium text-right whitespace-nowrap">Độ mới lạ (bits)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {metricsRows.length === 0 ? (
                      <tr>
                        <td colSpan={9} className="py-8 text-center text-[var(--text-muted)]">
                          Đang tải dữ liệu từ API /models/metrics...
                        </td>
                      </tr>
                    ) : (
                      metricsRows.map((row) => (
                        <tr
                          key={row.key}
                          className={`transition-colors duration-150 ${
                            row.key === "cluster_aware_mf"
                              ? "bg-[var(--accent-soft)]"
                              : "hover:bg-[var(--raised)]/60"
                          }`}
                        >
                          <td className="py-2.5 px-3 font-medium text-[var(--text-primary)] whitespace-nowrap">
                            <span className="inline-flex items-center gap-2">
                              <span
                                className="w-2.5 h-2.5 rounded-full shrink-0"
                                style={{ backgroundColor: MODEL_COLORS[row.key] || accentColor }}
                              />
                              {row.name}
                            </span>
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                            {row.rmse.toFixed(4)} ± {row.rmseStd.toFixed(4)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                            {row.mae.toFixed(4)} ± {row.maeStd.toFixed(4)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                            {row.p10.toFixed(4)} ± {row.p10Std.toFixed(4)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                            {row.r10.toFixed(4)} ± {row.r10Std.toFixed(4)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums font-medium text-[var(--text-primary)] whitespace-nowrap">
                            {row.ndcg10.toFixed(4)} ± {row.ndcg10Std.toFixed(4)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                            {row.coveragePct.toFixed(2)}% ± {row.coverageStdPct.toFixed(2)}%
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                            {row.diversity.toFixed(3)} ± {row.diversityStd.toFixed(3)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                            {row.novelty.toFixed(2)} ± {row.noveltyStd.toFixed(2)}
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
              <p className="text-[12px] text-[var(--text-muted)]">
                RMSE và MAE càng thấp càng tốt; P@10, R@10, NDCG@10, Độ bao phủ, Độ đa dạng và Độ mới lạ càng cao càng tốt
              </p>
            </div>

            <div className="bg-[var(--surface)] p-5 rounded-[12px] border border-[var(--border)] shadow-[var(--shadow-sm)] space-y-2.5">
              <h2 className="text-[15px] font-medium text-[var(--text-primary)]">Quy ước thực nghiệm</h2>
              <ul className="text-[13px] text-[var(--text-secondary)] space-y-1.5 list-disc pl-5">
                <li>Loại trừ các phim đã xem trong tập huấn luyện và kiểm định khỏi danh sách gợi ý top-k.</li>
                <li>Phân tách cố định 70% huấn luyện, 10% kiểm định, 20% kiểm thử (seed 42).</li>
                <li>Ngưỡng phản hồi tích cực từ 4.0 sao trở lên; độ mới lạ tính theo độ phổ biến trên tập huấn luyện.</li>
                <li>Đánh giá lặp trên 3 seed độc lập (0, 1, 2) và hiển thị thanh độ lệch chuẩn trên biểu đồ.</li>
              </ul>
            </div>
          </div>
        )}
      </main>

      <footer className="border-t border-[var(--border)] bg-[var(--surface)] mt-8">
        <div className="max-w-[1320px] mx-auto px-4 sm:px-6 py-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-[12px] text-[var(--text-muted)]">
          <div className="flex items-center gap-3">
            <a
              href="https://www.themoviedb.org/"
              target="_blank"
              rel="noreferrer"
              aria-label="The Movie Database (TMDB)"
              className="shrink-0 opacity-90 hover:opacity-100 transition-opacity duration-150"
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/tmdb-logo.svg" alt="TMDB" className="h-5 w-auto" />
            </a>
            <span>This product uses the TMDB API but is not endorsed or certified by TMDB.</span>
          </div>
          <span>MovieSeg · MovieLens 1M</span>
        </div>
      </footer>
    </div>
  );
}
