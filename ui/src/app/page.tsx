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

interface MetricsData {
  [key: string]: {
    rmse: number;
    mae: number;
    "precision@10"?: number;
    "ndcg@10"?: number;
    "coverage@10"?: number;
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

export default function Home() {
  const [activeTab, setActiveTab] = useState<"forYou" | "sampleUsers" | "rules" | "metrics">("forYou");
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

  // Tab 1: For You (Cold-start interactive recommendation)
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [searchResults, setSearchResults] = useState<MovieItem[]>([]);
  const [searching, setSearching] = useState<boolean>(false);
  const [selectedMovies, setSelectedMovies] = useState<MovieItem[]>([QUICK_MOVIES[0], QUICK_MOVIES[2]]);
  const [forYouResults, setForYouResults] = useState<{
    predicted_cluster: number;
    cluster_description: string;
    recommendations: RecommendationItem[];
  } | null>(null);
  const [loadingForYou, setLoadingForYou] = useState<boolean>(false);
  const [forYouVisibleCount, setForYouVisibleCount] = useState<number>(10);

  // Tab 2: Sample Users (Dataset Evaluation)
  const [sampleUserId, setSampleUserId] = useState<number>(1);
  const [selectedModel, setSelectedModel] = useState<string>("cluster");
  const [topK, setTopK] = useState<number>(10);
  const [sampleCluster, setSampleCluster] = useState<UserClusterData | null>(null);
  const [sampleRecs, setSampleRecs] = useState<RecommendationItem[]>([]);
  const [loadingSample, setLoadingSample] = useState<boolean>(false);

  // Tab 3: Association Rules
  const [ruleSearchId, setRuleSearchId] = useState<string>("");
  const [minLift, setMinLift] = useState<number>(1.0);
  const [rules, setRules] = useState<RuleItem[]>([]);
  const [loadingRules, setLoadingRules] = useState<boolean>(false);

  // Tab 4: Metrics
  const [metrics, setMetrics] = useState<MetricsData | null>(null);

  // Health check on load
  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((res) => res.json())
      .then((data) => setApiOnline(data.status === "healthy"))
      .catch(() => setApiOnline(false));
  }, []);

  // Search movies across all 3,883 MovieLens movies
  useEffect(() => {
    if (!searchQuery.trim()) {
      setSearchResults([]);
      return;
    }
    const timer = setTimeout(() => {
      setSearching(true);
      fetch(`${API_BASE}/movies?q=${encodeURIComponent(searchQuery.trim())}&limit=8`)
        .then((res) => res.json())
        .then((data) => setSearchResults(data.movies || []))
        .catch(() => setSearchResults([]))
        .finally(() => setSearching(false));
    }, 250);

    return () => clearTimeout(timer);
  }, [searchQuery]);

  // Handle adding movie to selected list
  const addMovie = (movie: MovieItem) => {
    if (!selectedMovies.some((m) => m.movie_id === movie.movie_id)) {
      setSelectedMovies([...selectedMovies, movie]);
    }
    setSearchQuery("");
    setSearchResults([]);
  };

  // Handle removing movie
  const removeMovie = (id: number) => {
    setSelectedMovies(selectedMovies.filter((m) => m.movie_id !== id));
  };

  // Submit cold-start recommendation for current user
  const handleGetForYouRecommendations = async () => {
    if (selectedMovies.length === 0) return;
    setLoadingForYou(true);
    setForYouVisibleCount(10);
    try {
      const res = await fetch(`${API_BASE}/recommend/cold-start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          favorite_movie_ids: selectedMovies.map((m) => m.movie_id),
          k: 50,
        }),
      });
      const data = await res.json();
      setForYouResults(data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingForYou(false);
    }
  };

  // Submit sample user testing
  const handleInspectSampleUser = async (uid: number) => {
    setSampleUserId(uid);
    setLoadingSample(true);
    try {
      const [clusterRes, recRes] = await Promise.all([
        fetch(`${API_BASE}/users/${uid}/cluster`),
        fetch(`${API_BASE}/users/${uid}/recommendations?k=${topK}&model=${selectedModel}`),
      ]);
      const clusterData = await clusterRes.json();
      const recData = await recRes.json();
      setSampleCluster(clusterData);
      setSampleRecs(recData.recommendations || []);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingSample(false);
    }
  };

  // Fetch association rules
  const handleFetchRules = async () => {
    setLoadingRules(true);
    try {
      const params = new URLSearchParams();
      if (ruleSearchId) params.append("movie_id", ruleSearchId);
      params.append("min_lift", minLift.toString());
      params.append("limit", "15");
      const res = await fetch(`${API_BASE}/rules?${params.toString()}`);
      const data = await res.json();
      setRules(data.rules || []);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingRules(false);
    }
  };

  // Fetch metrics when tab is clicked
  useEffect(() => {
    if (activeTab === "metrics" && !metrics) {
      fetch(`${API_BASE}/models/metrics`)
        .then((res) => res.json())
        .then((data) => setMetrics(data))
        .catch(console.error);
    }
  }, [activeTab, metrics]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-800">
      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="max-w-5xl mx-auto px-4 py-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-900">movieseg</h1>
            <p className="text-xs text-slate-500">Hệ thống gợi ý phim nhận biết phân khúc khán giả trên MovieLens 1M</p>
          </div>
          <div className="flex items-center gap-2">
            <span className="text-xs text-slate-500">Trạng thái:</span>
            {apiOnline === null ? (
              <span className="px-2 py-0.5 text-xs rounded bg-slate-100 text-slate-600 border border-slate-300">Đang kết nối</span>
            ) : apiOnline ? (
              <span className="px-2 py-0.5 text-xs rounded bg-emerald-50 text-emerald-700 border border-emerald-300">API Trực tuyến (:8000)</span>
            ) : (
              <span className="px-2 py-0.5 text-xs rounded bg-rose-50 text-rose-700 border border-rose-300">API Ngoại tuyến</span>
            )}
          </div>
        </div>
      </header>

      {/* Main Container */}
      <main className="max-w-5xl mx-auto px-4 py-6">
        {/* Navigation Tabs */}
        <div className="flex flex-wrap gap-1 p-1 bg-slate-200/70 rounded-xl mb-6">
          <button
            onClick={() => setActiveTab("forYou")}
            className={`px-4 py-2 text-xs font-semibold rounded-lg transition-colors ${
              activeTab === "forYou" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Gợi ý phim cho bạn
          </button>
          <button
            onClick={() => setActiveTab("sampleUsers")}
            className={`px-4 py-2 text-xs font-semibold rounded-lg transition-colors ${
              activeTab === "sampleUsers" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Kiểm thử tài khoản mẫu MovieLens
          </button>
          <button
            onClick={() => setActiveTab("rules")}
            className={`px-4 py-2 text-xs font-semibold rounded-lg transition-colors ${
              activeTab === "rules" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Khai phá luật kết hợp
          </button>
          <button
            onClick={() => setActiveTab("metrics")}
            className={`px-4 py-2 text-xs font-semibold rounded-lg transition-colors ${
              activeTab === "metrics" ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Báo cáo thực nghiệm
          </button>
        </div>

        {/* TAB 1: GỢI Ý PHIM CHO BẠN (TRẢI NGHIỆM THỰC TẾ) */}
        {activeTab === "forYou" && (
          <div className="space-y-6">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">Chọn những bộ phim bạn thích</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Tìm kiếm trong toàn bộ 3.883 bộ phim hoặc chọn nhanh các phim phổ biến bên dưới. Hệ thống sẽ phân tích gu thể loại của bạn, xếp vào cụm khán giả tương đồng và đưa ra đề xuất.
                </p>
              </div>

              {/* Movie Search Bar */}
              <div className="relative">
                <input
                  type="text"
                  placeholder="Gõ tên phim để tìm kiếm (ví dụ: Matrix, Titanic, Jurassic, Star Wars, Godfather...)"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full px-3.5 py-2 text-xs rounded-lg border border-slate-300 focus:outline-none focus:ring-1 focus:ring-slate-500"
                />
                {searching && (
                  <span className="absolute right-3 top-2.5 text-xs text-slate-400">Đang tìm...</span>
                )}

                {/* Search Results Dropdown */}
                {searchResults.length > 0 && (
                  <div className="absolute z-10 mt-1 w-full bg-white rounded-lg border border-slate-200 shadow-lg max-h-60 overflow-y-auto divide-y divide-slate-100">
                    {searchResults.map((m) => (
                      <div
                        key={m.movie_id}
                        onClick={() => addMovie(m)}
                        className="p-2.5 hover:bg-slate-50 cursor-pointer flex items-center justify-between text-xs"
                      >
                        <div>
                          <div className="font-medium text-slate-900">{m.title}</div>
                          <div className="text-[11px] text-slate-400">{m.genres}</div>
                        </div>
                        <span className="px-2 py-1 text-[11px] font-medium bg-indigo-50 text-indigo-700 rounded border border-indigo-200">
                          + Chọn
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Quick Pick Chips */}
              <div>
                <span className="text-[11px] font-medium text-slate-500 block mb-2">Hoặc chọn nhanh từ danh sách phổ biến:</span>
                <div className="flex flex-wrap gap-1.5">
                  {QUICK_MOVIES.map((m) => {
                    const isAdded = selectedMovies.some((sm) => sm.movie_id === m.movie_id);
                    return (
                      <button
                        key={m.movie_id}
                        type="button"
                        onClick={() => (isAdded ? removeMovie(m.movie_id) : addMovie(m))}
                        className={`px-2.5 py-1 text-xs rounded-full border transition-colors ${
                          isAdded
                            ? "bg-indigo-600 text-white border-indigo-600"
                            : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                        }`}
                      >
                        {m.title} {isAdded ? "✓" : "+"}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Selected Movies List */}
              <div className="border-t border-slate-100 pt-3">
                <span className="text-xs font-semibold text-slate-700 block mb-2">
                  Các phim bạn đã chọn ({selectedMovies.length} phim):
                </span>
                {selectedMovies.length === 0 ? (
                  <p className="text-xs text-slate-400 italic">Chưa chọn phim nào. Vui lòng chọn ít nhất 1 phim.</p>
                ) : (
                  <div className="flex flex-wrap gap-2">
                    {selectedMovies.map((m) => (
                      <span
                        key={m.movie_id}
                        className="inline-flex items-center gap-1.5 px-3 py-1 bg-slate-100 text-slate-800 rounded-lg text-xs border border-slate-200"
                      >
                        <span>{m.title}</span>
                        <button
                          type="button"
                          onClick={() => removeMovie(m.movie_id)}
                          className="text-slate-400 hover:text-slate-700 font-bold ml-1"
                        >
                          ×
                        </button>
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {/* Action Button */}
              <div className="pt-2 flex justify-end">
                <button
                  type="button"
                  onClick={handleGetForYouRecommendations}
                  disabled={loadingForYou || selectedMovies.length === 0}
                  className="px-5 py-2.5 bg-slate-900 text-white text-xs font-semibold rounded-lg hover:bg-slate-800 disabled:opacity-50 transition-colors"
                >
                  {loadingForYou ? "Đang phân tích gu và tạo danh sách..." : "Gợi ý phim cho tôi"}
                </button>
              </div>
            </div>

            {/* Recommendation Results */}
            {forYouResults && (
              <div className="space-y-4">
                <div className="bg-indigo-50/70 border border-indigo-200 p-4 rounded-xl">
                  <span className="text-xs text-indigo-600 font-medium block mb-0.5">Phân khúc khán giả phù hợp với bạn:</span>
                  <div className="text-base font-bold text-indigo-950 mb-1">
                    Cụm khán giả #{forYouResults.predicted_cluster}
                  </div>
                  <p className="text-xs text-indigo-800 leading-relaxed">
                    Sở thích thể loại nổi bật của cụm này: {forYouResults.cluster_description}
                  </p>
                </div>

                <div>
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1 mb-3">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Danh sách phim được đề xuất cho bạn
                    </h3>
                    <span className="text-xs text-slate-500 font-medium">
                      Hiển thị {Math.min(forYouVisibleCount, forYouResults.recommendations.length)} / {forYouResults.recommendations.length} phim
                    </span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {forYouResults.recommendations.slice(0, forYouVisibleCount).map((item, idx) => (
                      <div
                        key={item.movie_id}
                        className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex items-start justify-between gap-2"
                      >
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="text-xs font-bold text-slate-400">#{idx + 1}</span>
                            <span className="text-xs font-semibold text-slate-900">{item.title}</span>
                          </div>
                          <div className="flex flex-wrap gap-1 mt-1.5">
                            {item.genres.split("|").map((g) => (
                              <span key={g} className="px-1.5 py-0.5 text-[10px] bg-slate-100 text-slate-600 rounded">
                                {g}
                              </span>
                            ))}
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Load more button */}
                  {forYouVisibleCount < forYouResults.recommendations.length ? (
                    <div className="flex justify-center pt-4">
                      <button
                        type="button"
                        onClick={() =>
                          setForYouVisibleCount((prev) =>
                            Math.min(prev + 10, forYouResults.recommendations.length)
                          )
                        }
                        className="px-5 py-2.5 bg-white border border-slate-300 text-slate-800 text-xs font-semibold rounded-lg hover:bg-slate-50 hover:border-slate-400 transition-colors shadow-sm"
                      >
                        Xem thêm 10 phim nữa
                      </button>
                    </div>
                  ) : (
                    <div className="text-center text-xs text-slate-400 pt-4">
                      Đã hiển thị toàn bộ {forYouResults.recommendations.length} phim được đề xuất phù hợp nhất với cụm khán giả này
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 2: KIỂM THỬ TÀI KHOẢN MẪU MOVIELENS */}
        {activeTab === "sampleUsers" && (
          <div className="space-y-6">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">Kiểm thử trên người dùng có sẵn trong MovieLens</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Bộ dữ liệu có 6.040 người dùng cũ đã có lịch sử đánh giá. Chọn các tài khoản mẫu bên dưới để xem thuật toán hiểu gu và đề xuất phim như thế nào.
                </p>
              </div>

              {/* Sample User Presets */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <button
                  type="button"
                  onClick={() => handleInspectSampleUser(1)}
                  className={`p-3 text-left rounded-lg border text-xs transition-colors ${
                    sampleUserId === 1 ? "bg-indigo-50 border-indigo-300 text-indigo-950" : "bg-white border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <div className="font-bold text-slate-900">Người dùng #1 (Học sinh)</div>
                  <div className="text-[11px] text-slate-500 mt-0.5">Nữ, &lt;18 tuổi · Gu: Chính kịch / Tình cảm</div>
                </button>

                <button
                  type="button"
                  onClick={() => handleInspectSampleUser(2)}
                  className={`p-3 text-left rounded-lg border text-xs transition-colors ${
                    sampleUserId === 2 ? "bg-indigo-50 border-indigo-300 text-indigo-950" : "bg-white border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <div className="font-bold text-slate-900">Người dùng #2 (Trung niên)</div>
                  <div className="text-[11px] text-slate-500 mt-0.5">Nam, 56 tuổi · Gu: Hành động / Tội phạm</div>
                </button>

                <button
                  type="button"
                  onClick={() => handleInspectSampleUser(10)}
                  className={`p-3 text-left rounded-lg border text-xs transition-colors ${
                    sampleUserId === 10 ? "bg-indigo-50 border-indigo-300 text-indigo-950" : "bg-white border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <div className="font-bold text-slate-900">Người dùng #10 (Thanh niên)</div>
                  <div className="text-[11px] text-slate-500 mt-0.5">Nam, 35-44 tuổi · Gu: Hoạt hình / Hài</div>
                </button>
              </div>

              {/* Custom Controls */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-2 border-t border-slate-100">
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">Mã người dùng tùy chỉnh (1 - 6040)</label>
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
                    className="w-full px-3 py-1.5 text-xs rounded-lg border border-slate-300 bg-white focus:outline-none focus:ring-1 focus:ring-slate-500"
                  >
                    <option value="cluster">Cluster-Aware MF (Đề xuất)</option>
                    <option value="mf">Global Matrix Factorization</option>
                    <option value="baseline">Baseline (User/Item Bias)</option>
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">Số lượng Top-k</label>
                  <select
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    className="w-full px-3 py-1.5 text-xs rounded-lg border border-slate-300 bg-white focus:outline-none focus:ring-1 focus:ring-slate-500"
                  >
                    <option value={5}>Top 5</option>
                    <option value={10}>Top 10</option>
                    <option value={15}>Top 15</option>
                    <option value={20}>Top 20</option>
                    <option value={30}>Top 30</option>
                  </select>
                </div>
              </div>

              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={() => handleInspectSampleUser(sampleUserId)}
                  disabled={loadingSample}
                  className="px-4 py-2 bg-slate-900 text-white text-xs font-medium rounded-lg hover:bg-slate-800 disabled:opacity-50 transition-colors"
                >
                  {loadingSample ? "Đang xử lý..." : "Chạy kiểm thử cho người dùng này"}
                </button>
              </div>
            </div>

            {/* Sample User Profile & Recommendations */}
            {sampleCluster && (
              <div className="space-y-4">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm text-xs">
                    <span className="text-slate-400 block mb-1">Hồ sơ người dùng</span>
                    <div className="font-bold text-slate-900 text-sm mb-2">Tài khoản #{sampleCluster.user_id}</div>
                    <div className="space-y-1 text-slate-600">
                      <div>Giới tính: <span className="font-medium text-slate-900">{sampleCluster.demographics.gender === "M" ? "Nam" : "Nữ"}</span></div>
                      <div>Độ tuổi: <span className="font-medium text-slate-900">{sampleCluster.demographics.age_desc}</span></div>
                      <div>Nghề nghiệp: <span className="font-medium text-slate-900">{sampleCluster.demographics.occupation_desc}</span></div>
                    </div>
                  </div>

                  <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm text-xs">
                    <span className="text-slate-400 block mb-1">Phân khúc khán giả</span>
                    <div className="font-bold text-indigo-600 text-sm mb-2">Cụm #{sampleCluster.cluster}</div>
                    <p className="text-slate-600 leading-relaxed bg-slate-50 p-2 rounded border border-slate-100">
                      {sampleCluster.cluster_description}
                    </p>
                  </div>
                </div>

                <div>
                  <h3 className="text-sm font-semibold text-slate-900 mb-3">
                    Kết quả gợi ý phim ({sampleRecs.length} phim)
                  </h3>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {sampleRecs.map((item, idx) => (
                      <div
                        key={item.movie_id}
                        className="bg-white p-3.5 rounded-xl border border-slate-200 shadow-sm flex items-start justify-between gap-2"
                      >
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="text-xs font-bold text-slate-400">#{idx + 1}</span>
                            <span className="text-xs font-semibold text-slate-900">{item.title}</span>
                          </div>
                          <div className="flex flex-wrap gap-1 mt-1">
                            {item.genres.split("|").map((g) => (
                              <span key={g} className="px-1.5 py-0.5 text-[10px] bg-slate-100 text-slate-600 rounded">
                                {g}
                              </span>
                            ))}
                          </div>
                        </div>
                        {item.predicted_rating !== undefined && (
                          <div className="text-right whitespace-nowrap">
                            <span className="text-[10px] text-slate-400 block">Điểm dự đoán</span>
                            <span className="text-xs font-bold text-indigo-600">{item.predicted_rating} / 5.0</span>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 3: LUẬT KẾT HỢP */}
        {activeTab === "rules" && (
          <div className="space-y-6">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <div>
                <h2 className="text-base font-semibold text-slate-900">Tra cứu các phim hay được thích chung</h2>
                <p className="text-xs text-slate-500">
                  Khai phá bằng thuật toán FP-Growth. Xem các cặp phim có xu hướng được cùng một nhóm người xem đánh giá cao.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">Mã phim (Movie ID, ví dụ 260)</label>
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
                      <th className="py-2.5 px-3 font-medium">Nếu thích phim này</th>
                      <th className="py-2.5 px-3 font-medium">Thì khả năng cao cũng thích</th>
                      <th className="py-2.5 px-3 font-medium text-right">Support</th>
                      <th className="py-2.5 px-3 font-medium text-right">Confidence</th>
                      <th className="py-2.5 px-3 font-medium text-right">Lift</th>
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
                Bấm nút &quot;Tìm luật kết hợp&quot; để hiển thị danh sách luật.
              </div>
            )}
          </div>
        )}

        {/* TAB 4: BÁO CÁO THỰC NGHIỆM */}
        {activeTab === "metrics" && (
          <div className="space-y-6">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Bảng so sánh hiệu năng các mô hình</h2>
              <p className="text-xs text-slate-500">Đánh giá độc lập trên tập test set của MovieLens 1M</p>
            </div>

            {metrics && (
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                {Object.entries(metrics).map(([name, m]) => (
                  <div key={name} className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm space-y-2.5 text-xs">
                    <span className="font-bold uppercase tracking-wider text-indigo-600 block">
                      {name === "baseline" ? "Baseline" : name === "global_mf" ? "Global MF" : "Cluster-Aware MF"}
                    </span>
                    <div className="space-y-1.5">
                      <div className="flex justify-between">
                        <span className="text-slate-500">RMSE (Sai số dự đoán):</span>
                        <span className="font-semibold text-slate-800">{m.rmse.toFixed(4)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">MAE (Sai số tuyệt đối):</span>
                        <span className="font-semibold text-slate-800">{m.mae.toFixed(4)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Precision@10:</span>
                        <span className="font-semibold text-slate-800">{(m["precision@10"] || 0).toFixed(4)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">NDCG@10 (Thứ hạng):</span>
                        <span className="font-semibold text-slate-800">{(m["ndcg@10"] || 0).toFixed(4)}</span>
                      </div>
                      <div className="flex justify-between border-t border-slate-100 pt-1.5">
                        <span className="text-slate-500">Catalog Coverage@10:</span>
                        <span className="font-bold text-emerald-600">
                          {((m["coverage@10"] || 0) * 100).toFixed(2)}%
                        </span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm space-y-1.5 text-xs text-slate-600">
              <h3 className="font-semibold text-slate-900">Kết luận chính của bài tập lớn</h3>
              <p>- Mô hình theo cụm (Cluster-Aware MF) đạt độ phủ danh mục gấp hơn 3.4 lần mô hình toàn cục (2.03% so với 0.59%), giúp gợi ý đa dạng hơn và tránh thiên lệch phim bom tấn.</p>
              <p>- Đối với người dùng mới (Cold-Start), việc gán cụm từ 2-3 phim yêu thích ban đầu mang lại danh sách gợi ý mang tính định hướng cao ngay từ đầu.</p>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
