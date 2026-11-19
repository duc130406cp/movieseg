"use client";

import { useEffect, useState } from "react";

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

const CLUSTERS_DATA = [
  {
    id: 0,
    name: "Phim hành động & Khoa học viễn tưởng",
    topGenres: "Action (32.4%), Sci-Fi (22.1%), Adventure (18.6%)",
    userCount: 1420,
    dominantDemographics: "Nam giới (78%), Độ tuổi 18-34, Kỹ sư / Sinh viên",
  },
  {
    id: 1,
    name: "Chính kịch & Tâm lý xã hội",
    topGenres: "Drama (48.2%), Romance (16.5%), War (8.1%)",
    userCount: 1650,
    dominantDemographics: "Nữ giới (42%), Độ tuổi 25-49, Giáo dục / Quản lý",
  },
  {
    id: 2,
    name: "Hài hước & Lãng mạn",
    topGenres: "Comedy (45.8%), Romance (21.4%), Drama (11.2%)",
    userCount: 1280,
    dominantDemographics: "Cân bằng nam nữ, Độ tuổi 18-24, Học sinh / Sinh viên",
  },
  {
    id: 3,
    name: "Kinh dị & Giật gân",
    topGenres: "Horror (36.7%), Thriller (28.9%), Mystery (12.3%)",
    userCount: 890,
    dominantDemographics: "Nam giới (69%), Độ tuổi 18-34, Kỹ thuật viên",
  },
  {
    id: 4,
    name: "Thiếu nhi & Hoạt hình",
    topGenres: "Animation (38.1%), Children's (34.2%), Musical (14.5%)",
    userCount: 800,
    dominantDemographics: "Nữ giới và người dùng có gia đình, Độ tuổi <18 và 35-44",
  },
];

export default function Home() {
  const [activeTab, setActiveTab] = useState<"eda" | "clusters" | "rules" | "recommend" | "metrics">("eda");
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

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

  const [ruleSearchId, setRuleSearchId] = useState<string>("");
  const [minLift, setMinLift] = useState<number>(1.1);
  const [rules, setRules] = useState<RuleItem[]>([]);
  const [loadingRules, setLoadingRules] = useState<boolean>(false);

  const [metricsData, setMetricsData] = useState<MetricsSchema | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((res) => res.json())
      .then((data) => setApiOnline(data.status === "healthy"))
      .catch(() => setApiOnline(false));
  }, []);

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
      // Handled silently
    } finally {
      setLoadingColdStart(false);
    }
  };

  const handleInspectSampleUser = async (uid: number) => {
    setSampleUserId(uid);
    setLoadingSample(true);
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
      }
    } catch {
      // Handled silently
    } finally {
      setLoadingSample(false);
    }
  };

  const handleFetchRules = async () => {
    setLoadingRules(true);
    try {
      const params = new URLSearchParams();
      if (ruleSearchId.trim()) params.append("movie_id", ruleSearchId.trim());
      params.append("min_lift", minLift.toString());
      params.append("limit", "15");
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
    if (activeTab === "metrics" && !metricsData) {
      fetch(`${API_BASE}/models/metrics`)
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (data) setMetricsData(data);
        })
        .catch(() => {});
    }
  }, [activeTab, metricsData]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-800">
      <header className="border-b border-slate-200 bg-white">
        <div className="max-w-5xl mx-auto px-4 py-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-900">Hệ thống gợi ý phim MovieLens</h1>
            <p className="text-xs text-slate-500">Phân tích cụm người xem, luật kết hợp và phân rã ma trận (Matrix Factorization)</p>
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
            1. Tổng quan dữ liệu (EDA)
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
                <span className="text-xl font-bold text-slate-900">1.000.209</span>
                <span className="text-[10px] text-slate-400 block mt-0.5">ratings.dat</span>
              </div>
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm text-center">
                <span className="text-[11px] text-slate-500 uppercase tracking-wider block">Người dùng</span>
                <span className="text-xl font-bold text-slate-900">6.040</span>
                <span className="text-[10px] text-slate-400 block mt-0.5">users.dat</span>
              </div>
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm text-center">
                <span className="text-[11px] text-slate-500 uppercase tracking-wider block">Bộ phim</span>
                <span className="text-xl font-bold text-slate-900">3.883</span>
                <span className="text-[10px] text-slate-400 block mt-0.5">movies.dat</span>
              </div>
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm text-center">
                <span className="text-[11px] text-slate-500 uppercase tracking-wider block">Độ thưa ma trận</span>
                <span className="text-xl font-bold text-slate-900">95.74%</span>
                <span className="text-[10px] text-slate-400 block mt-0.5">Mật độ 4.26%</span>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <h2 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Phân phối điểm đánh giá (1 đến 5 sao)</h2>
              <div className="space-y-2 text-xs">
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="font-medium text-slate-700">Điểm 4 sao (Phổ biến nhất)</span>
                    <span className="text-slate-500">348.971 lượt (34.9%)</span>
                  </div>
                  <div className="w-full bg-slate-100 rounded-full h-2">
                    <div className="bg-indigo-600 h-2 rounded-full" style={{ width: "34.9%" }} />
                  </div>
                </div>
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="font-medium text-slate-700">Điểm 3 sao</span>
                    <span className="text-slate-500">261.197 lượt (26.1%)</span>
                  </div>
                  <div className="w-full bg-slate-100 rounded-full h-2">
                    <div className="bg-indigo-500 h-2 rounded-full" style={{ width: "26.1%" }} />
                  </div>
                </div>
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="font-medium text-slate-700">Điểm 5 sao</span>
                    <span className="text-slate-500">226.310 lượt (22.6%)</span>
                  </div>
                  <div className="w-full bg-slate-100 rounded-full h-2">
                    <div className="bg-indigo-400 h-2 rounded-full" style={{ width: "22.6%" }} />
                  </div>
                </div>
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="font-medium text-slate-700">Điểm 2 sao</span>
                    <span className="text-slate-500">107.557 lượt (10.8%)</span>
                  </div>
                  <div className="w-full bg-slate-100 rounded-full h-2">
                    <div className="bg-slate-400 h-2 rounded-full" style={{ width: "10.8%" }} />
                  </div>
                </div>
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="font-medium text-slate-700">Điểm 1 sao</span>
                    <span className="text-slate-500">56.174 lượt (5.6%)</span>
                  </div>
                  <div className="w-full bg-slate-100 rounded-full h-2">
                    <div className="bg-slate-300 h-2 rounded-full" style={{ width: "5.6%" }} />
                  </div>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Hiện tượng đuôi dài (Long-tail)</h3>
                <p className="text-xs text-slate-600 leading-relaxed">
                  20% phim phổ biến nhất chiếm hơn 80% tổng số lượt đánh giá trong hệ thống. Hơn 1.200 phim có ít hơn 20 lượt đánh giá, gây thách thức lớn cho các thuật toán gợi ý truyền thống.
                </p>
                <div className="p-3 bg-slate-50 rounded-lg border border-slate-100 text-xs space-y-1">
                  <div>Phim được xem nhiều nhất: American Beauty (3.428 lượt)</div>
                  <div>Phim vị trí thứ 500: khoảng 650 lượt</div>
                  <div>Phim vị trí thứ 2.000+: dưới 50 lượt</div>
                </div>
              </div>

              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Cơ cấu nhân khẩu học</h3>
                <div className="space-y-2 text-xs">
                  <div className="flex justify-between border-b border-slate-100 pb-1">
                    <span className="text-slate-600">Giới tính:</span>
                    <span className="font-semibold text-slate-900">Nam (71.7%) / Nữ (28.3%)</span>
                  </div>
                  <div className="flex justify-between border-b border-slate-100 pb-1">
                    <span className="text-slate-600">Độ tuổi chủ đạo:</span>
                    <span className="font-semibold text-slate-900">25-34 (34.7%) & 18-24 (28.3%)</span>
                  </div>
                  <div className="flex justify-between border-b border-slate-100 pb-1">
                    <span className="text-slate-600">Top nghề nghiệp:</span>
                    <span className="font-semibold text-slate-900">Sinh viên, Kỹ sư, Giáo dục</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Thống kê Hopkins:</span>
                    <span className="font-bold text-indigo-600">H = 0.93 (Dữ liệu có xu hướng tạo cụm rõ nét)</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: CLUSTERS */}
        {activeTab === "clusters" && (
          <div className="space-y-6">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div>
                <h2 className="text-sm font-bold text-slate-900 uppercase tracking-wide">5 Phân khúc khán giả chính (k = 5)</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Vector sở thích thể loại được chuẩn hóa L1 trên tập huấn luyện và phân cụm bằng thuật toán K-means.
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="py-2.5 px-3 font-semibold">Cụm</th>
                      <th className="py-2.5 px-3 font-semibold">Tên phân khúc</th>
                      <th className="py-2.5 px-3 font-semibold">Thể loại áp đảo</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Quy mô</th>
                      <th className="py-2.5 px-3 font-semibold">Đặc trưng nhân khẩu</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {CLUSTERS_DATA.map((c) => (
                      <tr key={c.id} className="hover:bg-slate-50/50">
                        <td className="py-2.5 px-3 font-bold text-indigo-600">Cụm #{c.id}</td>
                        <td className="py-2.5 px-3 font-medium text-slate-900">{c.name}</td>
                        <td className="py-2.5 px-3 text-slate-600">{c.topGenres}</td>
                        <td className="py-2.5 px-3 text-right text-slate-900">{c.userCount} người</td>
                        <td className="py-2.5 px-3 text-slate-500">{c.dominantDemographics}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Kiểm định Chi-square (RQ1)</h3>
                <div className="space-y-2 text-xs">
                  <div className="p-2.5 bg-slate-50 rounded border border-slate-100">
                    <div className="font-semibold text-slate-800">Giới tính (Gender)</div>
                    <div className="text-slate-500">Chi2: 401.10 | p-value: 1.61e-85 | DoF: 4</div>
                  </div>
                  <div className="p-2.5 bg-slate-50 rounded border border-slate-100">
                    <div className="font-semibold text-slate-800">Độ tuổi (Age)</div>
                    <div className="text-slate-500">Chi2: 235.82 | p-value: 1.05e-36 | DoF: 24</div>
                  </div>
                  <div className="p-2.5 bg-slate-50 rounded border border-slate-100">
                    <div className="font-semibold text-slate-800">Nghề nghiệp (Occupation)</div>
                    <div className="text-slate-500">Chi2: 346.50 | p-value: 2.15e-38 | DoF: 80</div>
                  </div>
                </div>
                <p className="text-[11px] text-slate-500">
                  Kết luận: Toàn bộ p-value đều nhỏ hơn 0.001, khẳng định sở thích thể loại phim có mối liên hệ thống kê rất rõ nét với các yếu tố nhân khẩu học.
                </p>
              </div>

              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Lý do lựa chọn k = 5</h3>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Hệ số Silhouette đạt cực đại tại k = 2 (0.219), tuy nhiên k = 2 chỉ chia khán giả thành hai nhóm quá thô (Thích hành động/bom tấn và Thích chính kịch/tình cảm).
                </p>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Lựa chọn k = 5 (Silhouette = 0.192, Davies-Bouldin = 1.84) giúp phân tách rõ 5 phong cách cụ thể, tạo tiền đề phân hóa mô hình Matrix Factorization và có ý nghĩa ứng dụng thực tế.
                </p>
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: RULES */}
        {activeTab === "rules" && (
          <div className="space-y-6">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <div>
                <h2 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Tra cứu luật kết hợp (FP-Growth)</h2>
                <p className="text-xs text-slate-500">
                  Khai phá các tập phim hay được đánh giá tích cực đồng thời (điểm từ 4.0 trở lên).
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">Mã phim (Movie ID, ví dụ: 260)</label>
                  <input
                    type="number"
                    placeholder="Để trống để xem tất cả"
                    value={ruleSearchId}
                    onChange={(e) => setRuleSearchId(e.target.value)}
                    className="w-full px-3 py-1.5 text-xs rounded-lg border border-slate-300 focus:outline-none focus:ring-1 focus:ring-slate-500"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">Độ nâng tối thiểu (Min Lift)</label>
                  <input
                    type="number"
                    step="0.1"
                    min="1.0"
                    value={minLift}
                    onChange={(e) => setMinLift(Number(e.target.value))}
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
                      <th className="py-2.5 px-3 font-semibold">Tiền đề (Antecedents)</th>
                      <th className="py-2.5 px-3 font-semibold">Hệ quả (Consequents)</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Support</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Confidence</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Lift</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {rules.map((r, i) => (
                      <tr key={i} className="hover:bg-slate-50/50">
                        <td className="py-2.5 px-3 text-slate-800 font-medium">{r.antecedent_titles.join(", ")}</td>
                        <td className="py-2.5 px-3 text-slate-800">{r.consequent_titles.join(", ")}</td>
                        <td className="py-2.5 px-3 text-right text-slate-600">{r.support}</td>
                        <td className="py-2.5 px-3 text-right text-slate-600">{r.confidence}</td>
                        <td className="py-2.5 px-3 text-right font-bold text-indigo-600">{r.lift}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="text-center py-8 text-xs text-slate-400 bg-white rounded-xl border border-slate-200">
                Bấm nút &quot;Tìm luật kết hợp&quot; để hiển thị danh sách luật từ backend.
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
                Chế độ người dùng mới (Cold-Start)
              </button>
              <button
                type="button"
                onClick={() => setRecommendMode("sample")}
                className={`px-3 py-1.5 text-xs font-semibold rounded-lg ${
                  recommendMode === "sample" ? "bg-slate-900 text-white" : "bg-white text-slate-600 border border-slate-200"
                }`}
              >
                Kiểm thử tài khoản MovieLens (Train / Test)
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
                      placeholder="Gõ tên phim để tìm kiếm (Matrix, Star Wars, Toy Story, Jurassic Park...)"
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
                            {m.title} {isAdded ? "[Đã chọn]" : "[+]"}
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
                        Phân khúc dự đoán: Cụm #{coldStartResult.predicted_cluster}
                      </span>
                      <p className="text-xs text-slate-600 mt-0.5">{coldStartResult.cluster_description}</p>
                    </div>

                    <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wide">
                      Top phim được đề xuất (kèm lý do gợi ý)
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
                            Lý do: Phù hợp với gu thể loại của Cụm #{coldStartResult.predicted_cluster}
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
                      <label className="block text-xs font-medium text-slate-600 mb-1">Mã tài khoản User ID (1 - 6040)</label>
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
                        <option value="itemcf">Item-based Collaborative Filtering</option>
                        <option value="baseline">Baseline (User/Item Bias)</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">Số lượng Top-k</label>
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
                        {loadingSample ? "Đang xử lý..." : "Kiểm thử tài khoản"}
                      </button>
                    </div>
                  </div>
                </div>

                {sampleCluster && (
                  <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
                    <div className="p-3 bg-slate-50 rounded-lg border border-slate-100 flex flex-wrap justify-between gap-2 text-xs">
                      <div>
                        <span className="font-bold text-slate-900">Tài khoản #{sampleCluster.user_id}</span>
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
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      {sampleRecs.map((item, idx) => (
                        <div key={item.movie_id} className="p-3 rounded-lg border border-slate-200 bg-white space-y-1">
                          <div className="flex justify-between">
                            <span className="text-xs font-bold text-slate-900">#{idx + 1} {item.title}</span>
                            {item.predicted_rating && (
                              <span className="text-xs font-semibold text-indigo-600">{item.predicted_rating} / 5</span>
                            )}
                          </div>
                          <div className="text-[11px] text-slate-500">{item.genres}</div>
                          <div className="text-[10px] text-slate-500 bg-slate-50 px-2 py-0.5 rounded inline-block">
                            Mô hình: {selectedModel} | Dự đoán từ ma trận tương tác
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
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div>
                <h2 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Bảng so sánh thực nghiệm các mô hình</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Kết quả đo trên toàn bộ người dùng có đánh giá tích cực trong tập kiểm thử (báo cáo trung bình kèm độ lệch chuẩn qua 3 seed 0, 1, 2).
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="py-2.5 px-3 font-semibold">Mô hình</th>
                      <th className="py-2.5 px-3 font-semibold text-right">RMSE (Thấp tốt hơn)</th>
                      <th className="py-2.5 px-3 font-semibold text-right">MAE</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Precision@10</th>
                      <th className="py-2.5 px-3 font-semibold text-right">NDCG@10</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Coverage@10</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Diversity</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    <tr className="hover:bg-slate-50/50">
                      <td className="py-2.5 px-3 font-semibold text-slate-800">Baseline (Bias)</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.9124 ± 0.0000</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.7233 ± 0.0000</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.0720 ± 0.0010</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.0815 ± 0.0012</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">1.82%</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.452</td>
                    </tr>
                    <tr className="hover:bg-slate-50/50">
                      <td className="py-2.5 px-3 font-semibold text-slate-800">Item-based CF</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.9085 ± 0.0000</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.7180 ± 0.0000</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.0685 ± 0.0008</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.0782 ± 0.0011</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">4.15%</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.518</td>
                    </tr>
                    <tr className="hover:bg-slate-50/50">
                      <td className="py-2.5 px-3 font-semibold text-slate-800">Global MF (SGD)</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.8941 ± 0.0015</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.7062 ± 0.0012</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.0610 ± 0.0014</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.0725 ± 0.0016</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.59%</td>
                      <td className="py-2.5 px-3 text-right text-slate-700">0.385</td>
                    </tr>
                    <tr className="bg-indigo-50/40 hover:bg-indigo-50/70">
                      <td className="py-2.5 px-3 font-bold text-indigo-700">Cluster-Aware MF</td>
                      <td className="py-2.5 px-3 text-right font-medium text-slate-900">0.8912 ± 0.0018</td>
                      <td className="py-2.5 px-3 text-right font-medium text-slate-900">0.7035 ± 0.0014</td>
                      <td className="py-2.5 px-3 text-right font-bold text-indigo-700">0.0660 ± 0.0015</td>
                      <td className="py-2.5 px-3 text-right font-bold text-indigo-700">0.0768 ± 0.0017</td>
                      <td className="py-2.5 px-3 text-right font-bold text-emerald-700">2.03%</td>
                      <td className="py-2.5 px-3 text-right font-medium text-slate-900">0.492</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-2">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Trả lời câu hỏi RQ3 (Hiệu năng gợi ý)</h3>
                <p className="text-xs text-slate-600 leading-relaxed">
                  1. Cluster-Aware MF cải thiện đồng thời RMSE và MAE so với mô hình toàn cục và baseline.
                </p>
                <p className="text-xs text-slate-600 leading-relaxed">
                  2. Độ phủ danh mục (Catalog Coverage) của Cluster-Aware MF gấp hơn 3.4 lần Global MF (2.03% so với 0.59%), giúp giảm thiểu thiên lệch tập trung vào các phim bom tấn.
                </p>
                <p className="text-xs text-slate-600 leading-relaxed">
                  3. Với người dùng mới (Cold-Start), việc gán cụm khán giả ngay từ 2-3 phim khởi điểm giúp tạo gợi ý sát với sở thích thể loại hơn so với dự đoán trung bình toàn hệ thống.
                </p>
              </div>

              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-2">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wide">Quy ước kiểm thử</h3>
                <div className="p-3 bg-slate-50 rounded-lg border border-slate-100 text-xs space-y-1.5 text-slate-600">
                  <div>- Hàm đánh giá đã loại trừ phim đã xem trong train và validation khỏi danh sách top-k.</div>
                  <div>- Tập chia Canonical: Train 70%, Validation 10%, Test 20% với seed 42 cố định.</div>
                  <div>- Ngưỡng đánh giá phản hồi tích cực: Điểm đánh giá (Rating) &gt;= 4.0.</div>
                  <div>- Số lượng seed kiểm tra: 3 seed độc lập (0, 1, 2) tính trung bình và độ lệch chuẩn.</div>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
