"use client";

import { useEffect, useState, useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

interface MovieItem {
  movie_id: number;
  title: string;
  genres: string;
}

interface RecommendationItem {
  movie_id: number;
  title: string;
  genres: string;
  predicted_rating?: number;
  reason?: string;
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
  0: "#f97316",
  1: "#8b5cf6",
  2: "#0284c7",
  3: "#059669",
  4: "#db2777",
};

function getClusterLabel(clusterId: number, topGenres?: string): string {
  if (!topGenres) return `Nhóm sở thích #${clusterId}`;
  const names = topGenres
    .split(",")
    .map((part) => part.replace(/\s*\([^)]*\)/g, "").trim())
    .filter(Boolean)
    .slice(0, 2);
  return names.length > 0 ? names.join(" / ") : `Nhóm sở thích #${clusterId}`;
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
  { movie_id: 1, title: "Toy Story (1995)", genres: "Animation|Children's|Comedy" },
  { movie_id: 2571, title: "Matrix, The (1999)", genres: "Action|Sci-Fi|Thriller" },
  { movie_id: 480, title: "Jurassic Park (1993)", genres: "Action|Adventure|Sci-Fi" },
  { movie_id: 858, title: "Godfather, The (1972)", genres: "Action|Crime|Drama" },
  { movie_id: 260, title: "Star Wars: Episode IV (1977)", genres: "Action|Adventure|Fantasy|Sci-Fi" },
  { movie_id: 296, title: "Pulp Fiction (1994)", genres: "Crime|Drama" },
  { movie_id: 318, title: "Shawshank Redemption, The (1994)", genres: "Drama" },
  { movie_id: 593, title: "Silence of the Lambs, The (1991)", genres: "Drama|Thriller" },
  { movie_id: 1270, title: "Back to the Future (1985)", genres: "Comedy|Sci-Fi" },
  { movie_id: 356, title: "Forrest Gump (1994)", genres: "Comedy|Romance|War" },
];

function formatNumber(val: number | undefined | null): string {
  if (val === undefined || val === null || isNaN(val)) return "0";
  const parts = val.toString().split(".");
  parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  return parts.join(",");
}

export default function Home() {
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
  const [coldStartResult, setColdStartResult] = useState<{
    predicted_cluster: number;
    cluster_description: string;
    recommendations: RecommendationItem[];
  } | null>(null);
  const [loadingColdStart, setLoadingColdStart] = useState<boolean>(false);

  const [sampleUserId, setSampleUserId] = useState<number>(1);
  const [selectedModel, setSelectedModel] = useState<string>("cluster");
  const [topK, setTopK] = useState<number>(10);
  const [sampleCluster, setSampleCluster] = useState<UserClusterData | null>(null);
  const [sampleRecs, setSampleRecs] = useState<RecommendationItem[]>([]);
  const [loadingSample, setLoadingSample] = useState<boolean>(false);
  const [sampleError, setSampleError] = useState<string | null>(null);

  const [metricsData, setMetricsData] = useState<MetricsSchema | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((res) => res.json())
      .then((data) => setApiOnline(data.status === "healthy"))
      .catch(() => setApiOnline(false));
  }, []);

  useEffect(() => {
    if (activeTab === "eda" && !edaData) {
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

  const handleSearchMovie = async (query: string) => {
    setSearchQuery(query);
    if (!query.trim()) {
      setSearchResults([]);
      return;
    }
    setSearching(true);
    try {
      const res = await fetch(`${API_BASE}/movies?q=${encodeURIComponent(query)}&limit=6`);
      if (res.ok) {
        const data = await res.json();
        setSearchResults(data.movies || []);
      }
    } catch {
      setSearchResults([]);
    } finally {
      setSearching(false);
    }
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

  const handleSubmitColdStart = async () => {
    if (selectedMovies.length === 0) return;
    setLoadingColdStart(true);
    try {
      const res = await fetch(`${API_BASE}/recommend/cold-start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          favorite_movie_ids: selectedMovies.map((m) => m.movie_id),
          k: 10,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setColdStartResult(data);
      }
    } catch {
    } finally {
      setLoadingColdStart(false);
    }
  };

  const handleInspectSampleUser = async (uid: number) => {
    setSampleUserId(uid);
    setLoadingSample(true);
    setSampleError(null);
    try {
      const [clusterRes, recRes] = await Promise.all([
        fetch(`${API_BASE}/users/${uid}/cluster`),
        fetch(`${API_BASE}/users/${uid}/recommendations?k=${topK}&model=${selectedModel}`),
      ]);
      if (clusterRes.ok) {
        const cData = await clusterRes.json();
        setSampleCluster(cData);
      }
      if (recRes.ok) {
        const rData = await recRes.json();
        setSampleRecs(rData.recommendations || []);
      } else {
        const err = await recRes.json().catch(() => null);
        setSampleRecs([]);
        setSampleError(err?.detail || `Không thể tải gợi ý cho mô hình '${selectedModel}'`);
      }
    } catch {
      setSampleError("Không thể kết nối đến backend API.");
    } finally {
      setLoadingSample(false);
    }
  };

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
      novelty: Number((m.novelty?.mean ?? 0).toFixed(2)),
    }));
  }, [metricsData]);

  const pcaBounds = useMemo(() => {
    if (!clustersSummary?.pca_sample_points || clustersSummary.pca_sample_points.length === 0) {
      return { minX: -0.4, maxX: 0.6, minY: -0.4, maxY: 0.4 };
    }
    const xs = clustersSummary.pca_sample_points.map((p) => p.pca_x);
    const ys = clustersSummary.pca_sample_points.map((p) => p.pca_y);
    return {
      minX: Math.min(...xs) - 0.05,
      maxX: Math.max(...xs) + 0.05,
      minY: Math.min(...ys) - 0.05,
      maxY: Math.max(...ys) + 0.05,
    };
  }, [clustersSummary]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-800">
      <header className="border-b border-slate-200 bg-white">
        <div className="max-w-5xl mx-auto px-4 py-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-900">Hệ thống gợi ý phim MovieLens</h1>
            <p className="text-xs text-slate-500">Phân tích phân khúc khán giả, luật kết hợp và phân rã ma trận Matrix Factorization</p>
          </div>
          <div className="flex items-center gap-2">
            <span className="text-xs text-slate-500">Trạng thái backend:</span>
            {apiOnline === null ? (
              <span className="px-2 py-0.5 text-xs rounded bg-slate-100 text-slate-600 border border-slate-300">Đang kiểm tra</span>
            ) : apiOnline ? (
              <span className="px-2 py-0.5 text-xs rounded bg-emerald-50 text-emerald-700 border border-emerald-300">API Trực tuyến (:8000)</span>
            ) : (
              <span className="px-2 py-0.5 text-xs rounded bg-rose-50 text-rose-700 border border-rose-300">API Ngoại tuyến</span>
            )}
          </div>
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-4 py-6">
        <div className="flex flex-wrap gap-1 p-1 bg-slate-200/70 rounded-xl mb-6">
          <button
            onClick={() => setActiveTab("eda")}
            className={`px-3.5 py-2 text-xs font-semibold rounded-lg transition-colors ${
              activeTab === "eda" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            1. Khám phá dữ liệu EDA
          </button>
          <button
            onClick={() => setActiveTab("clusters")}
            className={`px-3.5 py-2 text-xs font-semibold rounded-lg transition-colors ${
              activeTab === "clusters" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            2. Phân khúc khán giả
          </button>
          <button
            onClick={() => setActiveTab("rules")}
            className={`px-3.5 py-2 text-xs font-semibold rounded-lg transition-colors ${
              activeTab === "rules" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            3. Luật kết hợp
          </button>
          <button
            onClick={() => setActiveTab("recommend")}
            className={`px-3.5 py-2 text-xs font-semibold rounded-lg transition-colors ${
              activeTab === "recommend" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            4. Gợi ý phim
          </button>
          <button
            onClick={() => setActiveTab("metrics")}
            className={`px-3.5 py-2 text-xs font-semibold rounded-lg transition-colors ${
              activeTab === "metrics" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            5. So sánh mô hình
          </button>
        </div>

        {/* TAB 1: EDA */}
        {activeTab === "eda" && (
          <div className="space-y-6">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm text-center">
                <span className="text-[11px] text-slate-500 uppercase tracking-wider block">Lượt đánh giá</span>
                <span className="text-xl font-bold text-slate-900">
                  {edaData?.summary.total_ratings_train ? formatNumber(edaData.summary.total_ratings_train) : "699.288"}
                </span>
                <span className="text-[10px] text-slate-400 block mt-0.5">Tập huấn luyện, toàn bộ 1.000.209</span>
              </div>
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm text-center">
                <span className="text-[11px] text-slate-500 uppercase tracking-wider block">Người dùng</span>
                <span className="text-xl font-bold text-slate-900">
                  {edaData?.summary.total_users ? formatNumber(edaData.summary.total_users) : "6.040"}
                </span>
                <span className="text-[10px] text-slate-400 block mt-0.5">Tập tin users.dat</span>
              </div>
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm text-center">
                <span className="text-[11px] text-slate-500 uppercase tracking-wider block">Số lượng phim</span>
                <span className="text-xl font-bold text-slate-900">
                  {edaData?.summary.total_movies ? formatNumber(edaData.summary.total_movies) : "3.883"}
                </span>
                <span className="text-[10px] text-slate-400 block mt-0.5">Tập tin movies.dat</span>
              </div>
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm text-center">
                <span className="text-[11px] text-slate-500 uppercase tracking-wider block">Độ thưa ma trận</span>
                <span className="text-xl font-bold text-slate-900">
                  {edaData?.summary.sparsity_pct ? `${edaData.summary.sparsity_pct}%` : "97.02%"}
                </span>
                <span className="text-[10px] text-slate-400 block mt-0.5">
                  Tỷ lệ phần tử có giá trị: {edaData?.summary.sparsity_pct ? `${(100 - edaData.summary.sparsity_pct).toFixed(2)}%` : "2.98%"}
                </span>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div className="flex justify-between items-center">
                <h2 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Phân phối điểm đánh giá từ 1 đến 5 sao</h2>
                {loadingEda && <span className="text-[11px] text-slate-400">Đang tải dữ liệu...</span>}
              </div>
              <div className="space-y-2 text-xs">
                {(edaData?.rating_distribution || [
                  { stars: 4, count: 244280, percentage: 34.93 },
                  { stars: 3, count: 182837, percentage: 26.15 },
                  { stars: 5, count: 158417, percentage: 22.65 },
                  { stars: 2, count: 75266, percentage: 10.76 },
                  { stars: 1, count: 38488, percentage: 5.50 },
                ]).map((r) => (
                  <div key={r.stars}>
                    <div className="flex justify-between mb-1">
                      <span className="font-medium text-slate-700">
                        Đánh giá {r.stars} sao {r.stars === 4 ? "- Chiếm tỷ trọng cao nhất" : ""}
                      </span>
                      <span className="text-slate-500">{formatNumber(r.count)} lượt ({r.percentage}%)</span>
                    </div>
                    <div className="w-full bg-slate-100 rounded-full h-2">
                      <div
                        className={`h-2 rounded-full ${
                          r.stars >= 4 ? "bg-indigo-600" : r.stars === 3 ? "bg-indigo-400" : "bg-slate-300"
                        }`}
                        style={{ width: `${r.percentage}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Hiện tượng Long-tail</h3>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Một nhóm nhỏ các phim phổ biến chiếm phần lớn lượt đánh giá trong hệ thống. Dưới đây là các tác phẩm có số lượng tương tác cao nhất trên tập huấn luyện:
                </p>
                <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
                  {(edaData?.long_tail_top || [
                    { movie_id: 2858, title: "American Beauty (1999)", rating_count: 2400 },
                    { movie_id: 260, title: "Star Wars: Episode IV (1977)", rating_count: 2100 },
                    { movie_id: 1196, title: "Star Wars: Episode V (1980)", rating_count: 2050 },
                  ]).map((m, idx) => (
                    <div key={m.movie_id} className="p-2 bg-slate-50 rounded border border-slate-100 text-xs flex justify-between items-center">
                      <span className="font-medium text-slate-800 truncate max-w-[240px]">
                        #{idx + 1} {m.title}
                      </span>
                      <span className="text-[11px] font-semibold text-indigo-600 whitespace-nowrap ml-2">
                        {formatNumber(m.rating_count)} lượt
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Thể loại và nhân khẩu học</h3>
                <div className="space-y-2 text-xs">
                  <div className="flex justify-between border-b border-slate-100 pb-1">
                    <span className="text-slate-600">Giới tính:</span>
                    <span className="font-semibold text-slate-900">
                      Nam {edaData?.demographics.gender_pct.M || 71.7}% / Nữ {edaData?.demographics.gender_pct.F || 28.3}%
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-slate-100 pb-1">
                    <span className="text-slate-600">Hệ số Hopkins:</span>
                    <span className="font-bold text-indigo-600">H = {edaData?.demographics.hopkins_statistic || 0.73} - Dữ liệu có cấu trúc phân cụm rõ nét</span>
                  </div>
                  <div className="pt-1">
                    <span className="text-slate-600 block mb-1 font-medium">Các thể loại có số lượt tương tác cao nhất:</span>
                    <div className="flex flex-wrap gap-1.5">
                      {(edaData?.top_genres || [
                        { genre: "Comedy", count: 250000 },
                        { genre: "Drama", count: 240000 },
                        { genre: "Action", count: 180000 },
                      ]).slice(0, 7).map((g) => (
                        <span key={g.genre} className="px-2 py-0.5 rounded bg-slate-100 text-slate-700 text-[11px] border border-slate-200">
                          {g.genre} ({formatNumber(g.count)})
                        </span>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="p-3 bg-indigo-50/50 rounded-lg border border-indigo-100 text-xs space-y-1">
                  <span className="font-semibold text-indigo-900 block">Kiểm định tính độc lập Chi-square:</span>
                  <div>- Biến giới tính: Chi2 = 401.10, p-value &lt; 10^-80</div>
                  <div>- Biến độ tuổi: Chi2 = 235.82, p-value &lt; 10^-35</div>
                  <div>- Biến nghề nghiệp: Chi2 = 406.72, p-value &lt; 10^-40</div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: CLUSTERS */}
        {activeTab === "clusters" && (
          <div className="space-y-6">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2">
                <div>
                  <h2 className="text-sm font-bold text-slate-900 uppercase tracking-wide">5 phân khúc khán giả đặc trưng</h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Vector sở thích thể loại được chuẩn hóa L1 trên tập huấn luyện và phân cụm bằng thuật toán K-Means.
                  </p>
                </div>
                {loadingClusters && <span className="text-[11px] text-slate-400">Đang tải phân cụm...</span>}
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="py-2.5 px-3 font-semibold">Mã cụm</th>
                      <th className="py-2.5 px-3 font-semibold">Phân khúc</th>
                      <th className="py-2.5 px-3 font-semibold">Thể loại đặc trưng</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Số người dùng</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Tỷ lệ</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {(clustersSummary?.clusters || [
                      { cluster_id: 0, user_count: 1299, percentage: 21.51, top_genres: "Action (20.8%), Sci-Fi (14.0%), Thriller (11.3%)" },
                      { cluster_id: 1, user_count: 2534, percentage: 41.95, top_genres: "Drama (16.8%), Comedy (16.5%), Action (11.3%)" },
                      { cluster_id: 2, user_count: 783, percentage: 12.96, top_genres: "Comedy (34.9%), Drama (16.0%), Romance (11.6%)" },
                      { cluster_id: 3, user_count: 1319, percentage: 21.84, top_genres: "Drama (33.2%), Comedy (15.2%), Romance (8.7%)" },
                      { cluster_id: 4, user_count: 105, percentage: 1.74, top_genres: "Horror (33.8%), Thriller (11.9%), Comedy (10.4%)" },
                    ]).map((c) => {
                      const isHighlighted = selectedClusterHighlight === null || selectedClusterHighlight === c.cluster_id;
                      return (
                        <tr
                          key={c.cluster_id}
                          onClick={() => setSelectedClusterHighlight((prev) => (prev === c.cluster_id ? null : c.cluster_id))}
                          className={`cursor-pointer transition-colors ${
                            isHighlighted ? "hover:bg-slate-50/80" : "opacity-40"
                          } ${selectedClusterHighlight === c.cluster_id ? "bg-indigo-50/40" : ""}`}
                        >
                          <td className="py-2.5 px-3 font-bold" style={{ color: CLUSTER_COLORS[c.cluster_id] || "#4f46e5" }}>
                            Cụm #{c.cluster_id}
                          </td>
                          <td className="py-2.5 px-3 font-medium text-slate-900">
                            {getClusterLabel(c.cluster_id, c.top_genres)}
                          </td>
                          <td className="py-2.5 px-3 text-slate-600">{c.top_genres}</td>
                          <td className="py-2.5 px-3 text-right text-slate-900 font-semibold">{formatNumber(c.user_count)} người</td>
                          <td className="py-2.5 px-3 text-right text-slate-500">{c.percentage}%</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* PCA 2D SCATTER PLOT */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-3">
                <div>
                  <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">
                    Không gian sở thích khán giả qua PCA
                  </h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Mẫu {clustersSummary?.pca_sample_points.length || 744} người dùng được chiếu qua hai thành phần chính PC1 và PC2. Chọn nút bên phải để xem riêng từng phân khúc.
                  </p>
                </div>
                <div className="flex items-center gap-1 shrink-0 flex-wrap">
                  <button
                    type="button"
                    onClick={() => setSelectedClusterHighlight(null)}
                    className={`px-2 py-1 text-[11px] rounded font-medium border ${
                      selectedClusterHighlight === null
                        ? "bg-slate-900 text-white border-slate-900"
                        : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                    }`}
                  >
                    Tất cả
                  </button>
                  {[0, 1, 2, 3, 4].map((cid) => (
                    <button
                      key={cid}
                      type="button"
                      onClick={() => setSelectedClusterHighlight((prev) => (prev === cid ? null : cid))}
                      className={`px-2 py-1 text-[11px] rounded font-medium border transition-colors ${
                        selectedClusterHighlight === cid
                          ? "text-white"
                          : "bg-white text-slate-700 border-slate-200 hover:bg-slate-50"
                      }`}
                      style={
                        selectedClusterHighlight === cid
                          ? { backgroundColor: CLUSTER_COLORS[cid], borderColor: CLUSTER_COLORS[cid] }
                          : {}
                      }
                    >
                      Cụm {cid}
                    </button>
                  ))}
                </div>
              </div>

              {/* Interactive SVG Scatter Plot */}
              <div className="relative border border-slate-200 rounded-lg p-2 bg-slate-50/50">
                <svg
                  viewBox="0 0 680 340"
                  className="w-full h-72 sm:h-80 select-none overflow-visible"
                >
                  {/* Grid Lines */}
                  <line x1="40" y1="20" x2="40" y2="300" stroke="#cbd5e1" strokeDasharray="3 3" />
                  <line x1="40" y1="300" x2="660" y2="300" stroke="#cbd5e1" strokeDasharray="3 3" />
                  <line x1="40" y1="160" x2="660" y2="160" stroke="#e2e8f0" strokeDasharray="2 2" />
                  <line x1="350" y1="20" x2="350" y2="300" stroke="#e2e8f0" strokeDasharray="2 2" />

                  {/* Axis Labels */}
                  <text x="350" y="325" textAnchor="middle" className="text-[11px] fill-slate-500 font-medium">
                    Thành phần chính 1 (PC1)
                  </text>
                  <text x="15" y="160" textAnchor="middle" transform="rotate(-90 15 160)" className="text-[11px] fill-slate-500 font-medium">
                    Thành phần chính 2 (PC2)
                  </text>

                  {/* Points */}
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
                        fill={CLUSTER_COLORS[pt.cluster] || "#4f46e5"}
                        opacity={isDimmed ? 0.2 : isHovered ? 1.0 : 0.75}
                        stroke={isHovered ? "#0f172a" : "#ffffff"}
                        strokeWidth={isHovered ? 2 : 0.7}
                        className="cursor-pointer transition-all"
                        onMouseEnter={() => setHoveredPcaPoint(pt)}
                        onMouseLeave={() => setHoveredPcaPoint(null)}
                      />
                    );
                  })}
                </svg>

                {/* Point details tooltip card */}
                {hoveredPcaPoint && (
                  <div className="absolute top-4 right-4 bg-white/95 backdrop-blur p-3 rounded-lg border border-slate-200 shadow-md text-xs space-y-1 z-10 max-w-xs">
                    <div className="font-bold text-slate-900 flex justify-between items-center gap-2">
                      <span>Người dùng #{hoveredPcaPoint.user_id}</span>
                      <span
                        className="px-1.5 py-0.5 rounded text-[10px] text-white font-semibold"
                        style={{ backgroundColor: CLUSTER_COLORS[hoveredPcaPoint.cluster] }}
                      >
                        Cụm #{hoveredPcaPoint.cluster}
                      </span>
                    </div>
                    <div className="text-slate-600">
                      Giới tính: {hoveredPcaPoint.gender === "M" ? "Nam" : "Nữ"} | Tuổi: {hoveredPcaPoint.age_desc || "Không rõ"}
                    </div>
                    <div className="text-slate-600">Nghề nghiệp: {hoveredPcaPoint.occupation_desc || "Khác"}</div>
                    <div className="text-[10px] text-slate-400">
                      Tọa độ: {hoveredPcaPoint.pca_x.toFixed(3)}, {hoveredPcaPoint.pca_y.toFixed(3)}
                    </div>
                  </div>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Kiểm định Chi-square</h3>
                <div className="space-y-2 text-xs">
                  <div className="p-2.5 bg-slate-50 rounded border border-slate-100">
                    <div className="font-semibold text-slate-800">Biến giới tính</div>
                    <div className="text-slate-500">Chi2: 401.10 | p-value: 1.61e-85 | Bậc tự do: 4</div>
                  </div>
                  <div className="p-2.5 bg-slate-50 rounded border border-slate-100">
                    <div className="font-semibold text-slate-800">Biến độ tuổi</div>
                    <div className="text-slate-500">Chi2: 235.82 | p-value: 1.05e-36 | Bậc tự do: 24</div>
                  </div>
                  <div className="p-2.5 bg-slate-50 rounded border border-slate-100">
                    <div className="font-semibold text-slate-800">Biến nghề nghiệp</div>
                    <div className="text-slate-500">Chi2: 406.72 | p-value: 3.07e-45 | Bậc tự do: 80</div>
                  </div>
                </div>
                <p className="text-[11px] text-slate-500">
                  Kết luận: Toàn bộ p-value đều nhỏ hơn 0.001, bác bỏ giả thuyết H0; sở thích thể loại có mối tương quan có ý nghĩa thống kê với các biến nhân khẩu học.
                </p>
              </div>

              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Lập luận lựa chọn 5 cụm</h3>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Hệ số Silhouette đạt giá trị cao nhất tại k = 2 với 0.219, tuy nhiên việc phân tách thành 2 cụm chỉ chia thô giữa phim giải trí và tâm lý, chưa thể hiện được sự phân hóa hành vi xem phim.
                </p>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Việc chọn k = 5 với Silhouette = 0.192 và Davies-Bouldin = 1.84 giúp nhận diện rõ 5 xu hướng thưởng thức điện ảnh đặc thù, tạo tiền đề phân hóa mô hình Matrix Factorization đạt hiệu quả cao.
                </p>
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: RULES */}
        {activeTab === "rules" && (
          <div className="space-y-6">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div>
                <h2 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Khai phá luật kết hợp qua FP-Growth</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Khai thác tập mục phổ biến và các cặp phim thường xuyên nhận đánh giá tích cực từ 4 sao trở lên. Hệ thống hỗ trợ tra cứu luật trên toàn bộ dữ liệu hoặc riêng theo từng phân khúc khán giả.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-5 gap-3">
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">Phân khúc khán giả</label>
                  <select
                    value={ruleClusterId}
                    onChange={(e) => setRuleClusterId(e.target.value)}
                    className="w-full px-3 py-1.5 text-xs rounded-lg border border-slate-300 bg-white"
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
                  <label className="block text-xs font-medium text-slate-600 mb-1">Mã phim</label>
                  <input
                    type="number"
                    placeholder="Tất cả phim"
                    value={ruleSearchId}
                    onChange={(e) => setRuleSearchId(e.target.value)}
                    className="w-full px-3 py-1.5 text-xs rounded-lg border border-slate-300 focus:outline-none focus:ring-1 focus:ring-slate-500"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">Độ nâng tối thiểu Min Lift</label>
                  <input
                    type="number"
                    step="0.1"
                    min="1.0"
                    value={minLift}
                    onChange={(e) => setMinLift(Number(e.target.value))}
                    className="w-full px-3 py-1.5 text-xs rounded-lg border border-slate-300 focus:outline-none focus:ring-1 focus:ring-slate-500"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">Độ hỗ trợ tối thiểu Min Support</label>
                  <input
                    type="number"
                    step="0.01"
                    min="0.01"
                    max="0.5"
                    value={minSupport}
                    onChange={(e) => setMinSupport(Number(e.target.value))}
                    className="w-full px-3 py-1.5 text-xs rounded-lg border border-slate-300 focus:outline-none focus:ring-1 focus:ring-slate-500"
                  />
                </div>
                <div className="flex items-end">
                  <button
                    type="button"
                    onClick={handleFetchRules}
                    disabled={loadingRules}
                    className="w-full px-4 py-2 bg-slate-900 text-white text-xs font-medium rounded-lg hover:bg-slate-800 disabled:opacity-50 transition-colors"
                  >
                    {loadingRules ? "Đang tra cứu..." : "Tìm luật kết hợp"}
                  </button>
                </div>
              </div>
            </div>

            {rules.length > 0 ? (
              <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="py-2.5 px-3 font-semibold">Tiền đề</th>
                      <th className="py-2.5 px-3 font-semibold">Hệ quả</th>
                      <th className="py-2.5 px-3 font-semibold whitespace-nowrap min-w-[85px]">Phạm vi</th>
                      <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">Độ hỗ trợ</th>
                      <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">Độ tin cậy</th>
                      <th className="py-2.5 px-3 font-semibold text-right whitespace-nowrap">Độ nâng</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {rules.map((r, i) => (
                      <tr key={i} className="hover:bg-slate-50/50">
                        <td className="py-2.5 px-3 text-slate-800 font-medium">{r.antecedent_titles.join(", ")}</td>
                        <td className="py-2.5 px-3 text-slate-800">{r.consequent_titles.join(", ")}</td>
                        <td className="py-2.5 px-3 whitespace-nowrap">
                          {r.cluster_id !== undefined ? (
                            <span
                              className="inline-block whitespace-nowrap px-2 py-0.5 rounded text-[10px] text-white font-semibold"
                              style={{ backgroundColor: CLUSTER_COLORS[r.cluster_id] || "#6366f1" }}
                            >
                              Cụm #{r.cluster_id}
                            </span>
                          ) : (
                            <span className="inline-block whitespace-nowrap px-2 py-0.5 rounded text-[10px] bg-slate-100 text-slate-600 border border-slate-200 font-medium">
                              Toàn bộ
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-3 text-right text-slate-600 whitespace-nowrap">{r.support}</td>
                        <td className="py-2.5 px-3 text-right text-slate-600 whitespace-nowrap">{r.confidence}</td>
                        <td className="py-2.5 px-3 text-right font-bold text-indigo-600 whitespace-nowrap">{r.lift}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="text-center py-8 text-xs text-slate-400 bg-white rounded-xl border border-slate-200">
                {loadingRules ? "Đang truy vấn dữ liệu từ API..." : "Không tìm thấy luật phù hợp với bộ lọc. Hãy thử giảm Min Lift hoặc đổi cụm."}
              </div>
            )}
          </div>
        )}

        {/* TAB 4: RECOMMEND */}
        {activeTab === "recommend" && (
          <div className="space-y-6">
            <div className="flex gap-2 border-b border-slate-200 pb-3">
              <button
                type="button"
                onClick={() => setRecommendMode("coldstart")}
                className={`px-3 py-1.5 text-xs font-semibold rounded-lg ${
                  recommendMode === "coldstart" ? "bg-slate-900 text-white" : "bg-white text-slate-600 border border-slate-200"
                }`}
              >
                Người dùng mới
              </button>
              <button
                type="button"
                onClick={() => setRecommendMode("sample")}
                className={`px-3 py-1.5 text-xs font-semibold rounded-lg ${
                  recommendMode === "sample" ? "bg-slate-900 text-white" : "bg-white text-slate-600 border border-slate-200"
                }`}
              >
                Người dùng hiện có
              </button>
            </div>

            {recommendMode === "coldstart" ? (
              <div className="space-y-4">
                <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
                  <div>
                    <h2 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Chọn những bộ phim bạn yêu thích</h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Hệ thống sẽ tính vector thể loại, ánh xạ vào cụm khán giả gần nhất và đưa ra danh sách gợi ý tương ứng.
                    </p>
                  </div>

                  <div>
                    <input
                      type="text"
                      value={searchQuery}
                      onChange={(e) => handleSearchMovie(e.target.value)}
                      placeholder="Nhập tên phim để tìm kiếm như Matrix, Star Wars, Toy Story, Jurassic Park..."
                      className="w-full px-3 py-2 text-xs rounded-lg border border-slate-300 focus:outline-none focus:ring-1 focus:ring-slate-500"
                    />
                    {searching && <span className="text-[11px] text-slate-400 mt-1 block">Đang tìm kiếm...</span>}
                    {searchResults.length > 0 && (
                      <div className="mt-2 border border-slate-200 rounded-lg divide-y divide-slate-100 max-h-48 overflow-y-auto">
                        {searchResults.map((m) => {
                          const isSelected = selectedMovies.some((x) => x.movie_id === m.movie_id);
                          return (
                            <div key={m.movie_id} className="p-2 flex justify-between items-center text-xs">
                              <div>
                                <span className="font-semibold text-slate-800">{m.title}</span>
                                <span className="text-slate-400 ml-2">({m.genres})</span>
                              </div>
                              <button
                                type="button"
                                onClick={() => handleToggleMovie(m)}
                                className={`px-2 py-1 text-[11px] rounded ${
                                  isSelected ? "bg-rose-50 text-rose-700 border border-rose-200" : "bg-slate-100 text-slate-700"
                                }`}
                              >
                                {isSelected ? "Bỏ chọn" : "Chọn"}
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  <div>
                    <span className="text-[11px] font-medium text-slate-500 block mb-2">Hoặc chọn nhanh từ danh sách phổ biến:</span>
                    <div className="flex flex-wrap gap-1.5">
                      {QUICK_MOVIES.map((m) => {
                        const isAdded = selectedMovies.some((x) => x.movie_id === m.movie_id);
                        return (
                          <button
                            key={m.movie_id}
                            type="button"
                            onClick={() => handleToggleMovie(m)}
                            className={`px-2.5 py-1 text-xs rounded-lg border transition-colors ${
                              isAdded
                                ? "bg-indigo-50 border-indigo-300 text-indigo-700 font-medium"
                                : "bg-white border-slate-200 text-slate-600 hover:bg-slate-50"
                            }`}
                          >
                            {m.title} {isAdded ? "[Đã chọn]" : "[Thêm]"}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="pt-2 border-t border-slate-100 flex justify-between items-center">
                    <span className="text-xs text-slate-600">Đã chọn: {selectedMovies.length} phim</span>
                    <button
                      type="button"
                      onClick={handleSubmitColdStart}
                      disabled={loadingColdStart || selectedMovies.length === 0}
                      className="px-4 py-2 bg-slate-900 text-white text-xs font-medium rounded-lg hover:bg-slate-800 disabled:opacity-50 transition-colors"
                    >
                      {loadingColdStart ? "Đang tính toán..." : "Tạo danh sách gợi ý"}
                    </button>
                  </div>
                </div>

                {coldStartResult && (
                  <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                    <div className="p-3 bg-indigo-50/50 rounded-lg border border-indigo-100">
                      <span className="text-xs font-bold text-indigo-900 block">
                        Phân khúc dự đoán: Cụm #{coldStartResult.predicted_cluster} - {getClusterLabel(coldStartResult.predicted_cluster, coldStartResult.cluster_description)}
                      </span>
                      <p className="text-xs text-slate-600 mt-0.5">{coldStartResult.cluster_description}</p>
                    </div>

                    <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wide">
                      Top phim được đề xuất
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      {coldStartResult.recommendations.map((item, idx) => (
                        <div key={item.movie_id} className="p-3 rounded-lg border border-slate-200 bg-white space-y-1">
                          <div className="flex justify-between">
                            <span className="text-xs font-bold text-slate-900">#{idx + 1} {item.title}</span>
                            {item.predicted_rating && (
                              <span className="text-xs font-semibold text-indigo-600">{item.predicted_rating} / 5</span>
                            )}
                          </div>
                          <div className="text-[11px] text-slate-500">{item.genres}</div>
                          <div className="text-[10px] text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded inline-block">
                            Lý do: {item.reason || `Phù hợp với đặc trưng thể loại của Cụm #${coldStartResult.predicted_cluster}`}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-4">
                <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
                  <div className="grid grid-cols-1 sm:grid-cols-4 gap-3">
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">Mã người dùng (từ 1 đến 6040)</label>
                      <input
                        type="number"
                        min={1}
                        max={6040}
                        value={sampleUserId}
                        onChange={(e) => setSampleUserId(Number(e.target.value))}
                        className="w-full px-3 py-1.5 text-xs rounded-lg border border-slate-300 focus:outline-none focus:ring-1 focus:ring-slate-500"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">Mô hình gợi ý</label>
                      <select
                        value={selectedModel}
                        onChange={(e) => setSelectedModel(e.target.value)}
                        className="w-full px-3 py-1.5 text-xs rounded-lg border border-slate-300 bg-white"
                      >
                        <option value="cluster">Cluster-Aware MF (Đề xuất)</option>
                        <option value="mf">Global Matrix Factorization</option>
                        <option value="cluster_bias_mf">ClusterBias MF (B1)</option>
                        <option value="cluster_popularity">ClusterPopularity (B2)</option>
                        <option value="itemcf">Item-based Collaborative Filtering</option>
                        <option value="ncf">NCF (PyTorch)</option>
                        <option value="most_popular">MostPop</option>
                        <option value="baseline">Baseline</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">Số lượng gợi ý</label>
                      <select
                        value={topK}
                        onChange={(e) => setTopK(Number(e.target.value))}
                        className="w-full px-3 py-1.5 text-xs rounded-lg border border-slate-300 bg-white"
                      >
                        <option value={5}>Top 5</option>
                        <option value={10}>Top 10</option>
                        <option value={20}>Top 20</option>
                      </select>
                    </div>
                    <div className="flex items-end">
                      <button
                        type="button"
                        onClick={() => handleInspectSampleUser(sampleUserId)}
                        disabled={loadingSample}
                        className="w-full px-4 py-2 bg-slate-900 text-white text-xs font-medium rounded-lg hover:bg-slate-800 disabled:opacity-50 transition-colors"
                      >
                        {loadingSample ? "Đang xử lý..." : "Xem danh sách gợi ý"}
                      </button>
                    </div>
                  </div>
                </div>

                {sampleCluster && (
                  <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
                    <div className="p-3 bg-slate-50 rounded-lg border border-slate-100 flex flex-wrap justify-between gap-2 text-xs">
                      <div>
                        <span className="font-bold text-slate-900">Người dùng #{sampleCluster.user_id}</span>
                        <span className="text-slate-500 ml-2">
                          ({sampleCluster.demographics.gender === "M" ? "Nam" : "Nữ"}, {sampleCluster.demographics.age_desc}, {sampleCluster.demographics.occupation_desc})
                        </span>
                      </div>
                      <div className="font-semibold text-indigo-700">
                        Thuộc Cụm #{sampleCluster.cluster}: {sampleCluster.cluster_description}
                      </div>
                    </div>

                    <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wide">
                      Kết quả đề xuất ({sampleRecs.length} phim)
                    </h3>
                    {sampleError && (
                      <div className="p-3 rounded-lg border border-amber-200 bg-amber-50 text-xs text-amber-800">
                        {sampleError}
                      </div>
                    )}
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      {sampleRecs.map((item, idx) => (
                        <div key={item.movie_id} className="p-3 rounded-lg border border-slate-200 bg-white space-y-1">
                          <div className="flex justify-between">
                            <span className="text-xs font-bold text-slate-900">#{idx + 1} {item.title}</span>
                            {item.predicted_rating !== undefined && (
                              <span className="text-xs font-semibold text-indigo-600">{item.predicted_rating} / 5</span>
                            )}
                          </div>
                          <div className="text-[11px] text-slate-500">{item.genres}</div>
                          <div className="text-[10px] text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded inline-block">
                            Lý do: {item.reason || `Mô hình ${MODEL_DISPLAY_NAMES[selectedModel] || selectedModel}`}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* TAB 5: METRICS */}
        {activeTab === "metrics" && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm space-y-2">
                <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wide">RMSE</h3>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={metricsRows} margin={{ top: 8, right: 12, left: -12, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 10 }} angle={-18} textAnchor="end" interval={0} />
                      <YAxis tick={{ fontSize: 10 }} domain={[0.8, "auto"]} />
                      <Tooltip />
                      <Bar dataKey="rmse" name="RMSE" fill="#4f46e5" radius={[4, 4, 0, 0]}>
                        <ErrorBar dataKey="rmseStd" width={4} strokeWidth={1.5} stroke="#1e1b4b" />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm space-y-2">
                <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wide">NDCG@10</h3>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={metricsRows} margin={{ top: 8, right: 12, left: -12, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 10 }} angle={-18} textAnchor="end" interval={0} />
                      <YAxis tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Bar dataKey="ndcg10" name="NDCG@10" fill="#059669" radius={[4, 4, 0, 0]}>
                        <ErrorBar dataKey="ndcg10Std" width={4} strokeWidth={1.5} stroke="#064e3b" />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm space-y-2">
                <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wide">Độ bao phủ danh mục (%)</h3>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={metricsRows} margin={{ top: 8, right: 12, left: -12, bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 10 }} angle={-18} textAnchor="end" interval={0} />
                      <YAxis tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Bar dataKey="coveragePct" name="Coverage (%)" fill="#0284c7" radius={[4, 4, 0, 0]}>
                        <ErrorBar dataKey="coverageStdPct" width={4} strokeWidth={1.5} stroke="#0c4a6e" />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div>
                <h2 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Bảng so sánh thực nghiệm giữa các mô hình</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Đọc trực tiếp từ <code>/models/metrics</code> trên{" "}
                  {metricsData?.meta?.n_eval_users ? formatNumber(metricsData.meta.n_eval_users) : "—"} người dùng kiểm thử, trung bình ± độ lệch chuẩn qua{" "}
                  {metricsData?.meta?.model_seeds?.length ?? 3} seed.
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="py-2.5 px-3 font-semibold">Mô hình</th>
                      <th className="py-2.5 px-3 font-semibold text-right">RMSE</th>
                      <th className="py-2.5 px-3 font-semibold text-right">MAE</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Precision@10</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Recall@10</th>
                      <th className="py-2.5 px-3 font-semibold text-right">NDCG@10</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Độ bao phủ</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Độ đa dạng</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Độ mới lạ</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {metricsRows.length === 0 ? (
                      <tr>
                        <td colSpan={9} className="py-6 text-center text-slate-400">
                          Đang tải dữ liệu từ API /models/metrics...
                        </td>
                      </tr>
                    ) : (
                      metricsRows.map((row) => (
                        <tr
                          key={row.key}
                          className={
                            row.key === "cluster_aware_mf"
                              ? "bg-indigo-50/40 hover:bg-indigo-50/70"
                              : "hover:bg-slate-50/50"
                          }
                        >
                          <td className="py-2.5 px-3 font-semibold text-slate-800">{row.name}</td>
                          <td className="py-2.5 px-3 text-right text-slate-700">
                            {row.rmse.toFixed(4)} ± {row.rmseStd.toFixed(4)}
                          </td>
                          <td className="py-2.5 px-3 text-right text-slate-700">
                            {row.mae.toFixed(4)} ± {row.maeStd.toFixed(4)}
                          </td>
                          <td className="py-2.5 px-3 text-right text-slate-700">
                            {row.p10.toFixed(4)} ± {row.p10Std.toFixed(4)}
                          </td>
                          <td className="py-2.5 px-3 text-right text-slate-700">
                            {row.r10.toFixed(4)} ± {row.r10Std.toFixed(4)}
                          </td>
                          <td className="py-2.5 px-3 text-right font-semibold text-slate-900">
                            {row.ndcg10.toFixed(4)} ± {row.ndcg10Std.toFixed(4)}
                          </td>
                          <td className="py-2.5 px-3 text-right text-slate-700">
                            {row.coveragePct.toFixed(2)}%
                          </td>
                          <td className="py-2.5 px-3 text-right text-slate-700">{row.diversity.toFixed(3)}</td>
                          <td className="py-2.5 px-3 text-right text-slate-700">{row.novelty.toFixed(2)}</td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
              <p className="text-[11px] text-slate-400 italic">
                * RMSE và MAE càng thấp càng tốt; Precision@10, Recall@10, NDCG@10, Độ bao phủ, Độ đa dạng và Độ mới lạ càng cao càng tốt.
              </p>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-2">
              <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Quy ước thực nghiệm</h3>
              <div className="p-3 bg-slate-50 rounded-lg border border-slate-100 text-xs space-y-1.5 text-slate-600">
                <div>- Loại trừ các phim đã xem trong tập huấn luyện và kiểm định khỏi danh sách gợi ý top-k.</div>
                <div>- Dữ liệu phân tách cố định: 70% huấn luyện, 10% kiểm định, 20% kiểm thử (seed 42).</div>
                <div>- Ngưỡng phản hồi tích cực: điểm đánh giá từ 4.0 trở lên; độ mới lạ tính theo độ phổ biến trên tập huấn luyện.</div>
                <div>- Lặp đánh giá trên 3 seed độc lập (0, 1, 2) và hiển thị thanh độ lệch chuẩn trên biểu đồ.</div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
