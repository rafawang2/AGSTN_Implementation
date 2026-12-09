"""Plot Kaohsiung monitoring stations and district boundaries.

The script reads the monthly ``air_quality_hourly_selected_YYYY-MM.csv`` files,
keeps one coordinate per station, and saves a PNG map focused on Kaohsiung's
mainland area. Stations form an undirected complete graph with geodesic distance
in kilometres as edge weights. Edges are drawn as translucent dashed lines;
weights are exported to a companion CSV. It does not download boundary data; local county and district
boundary files are used by default and can be overridden with command-line args.

Example (run from the project folder)::

    python scripts/plot_kaohsiung_station_map.py

If a boundary file uses a different county-name field, specify it with
``--boundary-county-column``. Station coordinates default to TWD97 longitude /
latitude (EPSG:3824); ``--map-crs`` defaults to TWD97 / TM2 zone 121 (EPSG:3826).
"""

from __future__ import annotations

import argparse
from itertools import combinations
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.transforms import Bbox
import pandas as pd
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import unary_union

from preprocess_config import (
    add_config_argument, filter_station_frame, load_config, normalize_station_id,
)
try:
    import geopandas as gpd
except ImportError as exc:  # pragma: no cover - depends on the user's environment
    raise SystemExit(
        "缺少 geopandas。請先安裝：python -m pip install geopandas"
    ) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "monthly_output"
DEFAULT_BOUNDARY = (
    PROJECT_ROOT / "data" / "boundaries" / "縣市界線_TWD97" / "COUNTY_MOI_1090820.shp"
)
DEFAULT_DISTRICT_BOUNDARY = (
    PROJECT_ROOT
    / "data"
    / "boundaries"
    / "鄉鎮市區界線_TWD97經緯度"
    / "TOWN_MOI_1120317.shp"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "outputs" / "station_maps" / "kaohsiung_station_locations.png"
)

STATION_COLUMNS = ["site_id", "site_name", "county", "twd97_lon", "twd97_lat"]
EDGE_COLUMNS = [
    "source_site_id", "source_site_name", "target_site_id", "target_site_name",
    "distance_km",
]
BOUNDARY_COUNTY_COLUMN_CANDIDATES = (
    "COUNTYNAME",
    "COUNTY_NAM",
    "COUNTY",
    "county",
    "縣市名稱",
    "縣市名",
    "縣市",
)
BOUNDARY_ENCODING_CANDIDATES = ("UTF-8", "CP950", "Big5")
DISTRICT_NAME_COLUMN_CANDIDATES = (
    "TOWNNAME",
    "TOWN_NAME",
    "TOWN",
    "鄉鎮市區名稱",
    "鄉鎮市區名",
    "區名",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="將高雄市各區界線與測站位置繪製成 PNG。"
    )
    add_config_argument(parser)
    parser.add_argument(
        "--boundary",
        type=Path,
        default=DEFAULT_BOUNDARY,
        help=f"縣市界線檔案（作為高雄市外框；預設：{DEFAULT_BOUNDARY}）。",
    )
    parser.add_argument(
        "--district-boundary",
        type=Path,
        default=DEFAULT_DISTRICT_BOUNDARY,
        help=(
            "鄉鎮市區界線檔案（用於繪製各區邊界；"
            f"預設：{DEFAULT_DISTRICT_BOUNDARY}）。"
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"月資料 CSV 資料夾（預設：{DEFAULT_INPUT_DIR}）。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"輸出 PNG 路徑（預設：{DEFAULT_OUTPUT}）。",
    )
    parser.add_argument(
        "--station-crs",
        default="EPSG:3824",
        help="測站經緯度欄位所屬 CRS（預設：EPSG:3824，TWD97 經緯度）。",
    )
    parser.add_argument(
        "--map-crs",
        default="EPSG:3826",
        help="繪圖用投影 CRS（預設：EPSG:3826，TWD97 / TM2 zone 121）。",
    )
    parser.add_argument(
        "--boundary-county-column",
        default=None,
        help="縣市及區界線圖層中的縣市名稱欄位；省略時會嘗試常見欄名。",
    )
    parser.add_argument(
        "--boundary-county-name",
        default="高雄市",
        help="界線圖層中代表高雄市的欄位值（預設：高雄市）。",
    )
    parser.add_argument(
        "--label-stations",
        action="store_true",
        default=True,
        help="在站點旁顯示測站名稱及所屬行政區（預設顯示）。",
    )
    parser.add_argument(
        "--no-label-stations",
        dest="label_stations",
        action="store_false",
        help="關閉測站名稱及所屬行政區標籤。",
    )
    parser.add_argument(
        "--connect-stations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="繪製測站全連接圖；加 --no-connect-stations 可關閉（預設開啟）。",
    )
    parser.add_argument(
        "--edge-alpha",
        type=float,
        default=0.25,
        help="連線不透明度，0 完全透明、1 完全不透明（預設 0.25）。",
    )
    parser.add_argument(
        "--edge-linewidth",
        type=float,
        default=0.8,
        help="虛線邊的線寬（預設 0.8）。",
    )
    parser.add_argument(
        "--label-distances",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="在連線旁標示距離（km），預設開啟；加 --no-label-distances 可隱藏數字。",
    )
    parser.add_argument(
        "--offshore-cutoff-km",
        type=float,
        default=25.0,
        help=(
            "主圖保留距高雄本島最大連續陸塊此距離內的離島區塊；"
            "預設 25 公里，用來排除遠端外島。"
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="輸出圖片解析度（預設：220 dpi）。",
    )
    return parser.parse_args()


def read_station_csvs(input_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
    """Read monthly files and return one representative location per station."""

    if not input_dir.is_dir():
        raise FileNotFoundError(f"找不到月資料資料夾：{input_dir}")

    files = sorted(input_dir.glob("air_quality_hourly_selected_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"在 {input_dir} 找不到 air_quality_hourly_selected_YYYY-MM.csv"
        )

    frames: list[pd.DataFrame] = []
    for path in files:
        header = pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns
        header = header.astype(str).str.strip()
        missing = sorted(set(STATION_COLUMNS) - set(header))
        if missing:
            raise ValueError(f"{path.name} 缺少欄位：{', '.join(missing)}")

        frame = pd.read_csv(
            path,
            encoding="utf-8-sig",
            usecols=STATION_COLUMNS,
            low_memory=False,
        )
        frame.columns = frame.columns.astype(str).str.strip()
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    data["county"] = data["county"].astype("string").str.strip()
    data = data.loc[data["county"].eq("高雄市")].copy()
    if data.empty:
        raise ValueError("月資料中找不到 county 欄位為「高雄市」的測站。")

    data["site_id"] = data["site_id"].astype("string").str.strip()
    data["site_name"] = data["site_name"].astype("string").str.strip()
    for column in ("twd97_lon", "twd97_lat"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["site_id", "twd97_lon", "twd97_lat"])
    data = data.loc[data["site_id"].ne("")]
    if data.empty:
        raise ValueError("高雄市資料沒有可用的測站 ID 與座標。")

    # Hourly records repeat each station's coordinates. Select the most
    # frequently occurring coordinate pair, and report stations with conflicts
    # rather than silently hiding that source-data issue.
    coordinate_counts = (
        data.groupby(["site_id", "twd97_lon", "twd97_lat"], dropna=False)
        .size()
        .reset_index(name="record_count")
        .sort_values(
            ["site_id", "record_count", "twd97_lon", "twd97_lat"],
            ascending=[True, False, True, True],
        )
    )
    coordinate_variant_counts = coordinate_counts.groupby("site_id").size()
    conflicting_ids = coordinate_variant_counts[coordinate_variant_counts > 1].index
    if len(conflicting_ids):
        examples = ", ".join(map(str, list(conflicting_ids[:10])))
        suffix = "…" if len(conflicting_ids) > 10 else ""
        print(
            f"警告：{len(conflicting_ids)} 個測站出現多組座標；"
            f"地圖採用出現次數最多的座標。測站 ID：{examples}{suffix}"
        )

    locations = coordinate_counts.drop_duplicates("site_id")[
        ["site_id", "twd97_lon", "twd97_lat"]
    ]

    # Prefer the most frequently used Chinese station name when source files
    # contain both English and Chinese aliases for the same site_id.
    names = (
        data.dropna(subset=["site_name"])
        .loc[data["site_name"].ne("")]
        .groupby(["site_id", "site_name"])
        .size()
        .reset_index(name="record_count")
    )
    names["has_chinese"] = names["site_name"].str.contains(
        r"[\u4e00-\u9fff]", regex=True, na=False
    )
    names = names.sort_values(
        ["site_id", "has_chinese", "record_count", "site_name"],
        ascending=[True, False, False, True],
    )
    names = names.drop_duplicates("site_id")[["site_id", "site_name"]]
    stations = locations.merge(names, on="site_id", how="left")
    stations["site_name"] = stations["site_name"].fillna(
        "站點 " + stations["site_id"].astype(str)
    )

    # These columns are longitude/latitude. Catch swapped fields and projected
    # metre coordinates early; changing a CRS cannot repair malformed values.
    valid_lon = stations["twd97_lon"].between(-180, 180)
    valid_lat = stations["twd97_lat"].between(-90, 90)
    if not (valid_lon & valid_lat).all():
        raise ValueError(
            "座標值不像經緯度（經度需在 -180 到 180、緯度需在 -90 到 90）。"
            "請確認欄位沒有互換，且資料不是以公尺表示的投影座標。"
        )

    return stations, files


def build_station_graph(stations: pd.DataFrame, station_crs: str) -> pd.DataFrame:
    """Return one edge per unordered station pair; distance_km is the raw weight.

    Compute ellipsoidal geodesic distances in WGS84, independently of the map
    projection. No self-loops, inverse distances or normalization are applied.
    """
    geographic_points = gpd.GeoDataFrame(
        stations.copy(),
        geometry=gpd.points_from_xy(stations["twd97_lon"], stations["twd97_lat"]),
        crs=station_crs,
    ).to_crs("EPSG:4326")
    geographic_points["site_id"] = geographic_points["site_id"].map(normalize_station_id)
    if geographic_points["site_id"].duplicated().any():
        raise ValueError("測站圖不可包含重複的測站 ID。")
    geod = geographic_points.crs.get_geod()
    records = []
    for source, target in combinations(geographic_points.itertuples(), 2):
        _, _, distance_m = geod.inv(
            source.geometry.x, source.geometry.y, target.geometry.x, target.geometry.y,
        )
        if not math.isfinite(distance_m):
            raise ValueError(f"測站 {source.site_id} 與 {target.site_id} 的距離無法計算。")
        records.append({
            "source_site_id": source.site_id, "source_site_name": source.site_name,
            "target_site_id": target.site_id, "target_site_name": target.site_name,
            "distance_km": distance_m / 1000,
        })
    return pd.DataFrame.from_records(records, columns=EDGE_COLUMNS)


def read_kaohsiung_boundary(
    path: Path, county_column: str | None, county_name: str
) -> gpd.GeoDataFrame:
    if not path.exists():
        raise FileNotFoundError(f"找不到界線圖層：{path}")

    read_errors: list[str] = []
    last_values: list[str] = []
    for encoding in BOUNDARY_ENCODING_CANDIDATES:
        try:
            # Explicit encoding is needed for some Taiwan DBF files whose
            # language-driver byte is unset or whose .cpg is not honored.
            boundary = gpd.read_file(path, encoding=encoding)
        except Exception as exc:
            read_errors.append(f"{encoding}: {exc}")
            continue

        if boundary.empty:
            raise ValueError(f"界線圖層沒有任何圖徵：{path}")
        if boundary.crs is None:
            raise ValueError(
                "界線圖層沒有 CRS 資訊。請先為圖層指定正確 CRS，再重新執行。"
            )

        detected_column = county_column
        if detected_column is None:
            detected_column = next(
                (
                    name
                    for name in BOUNDARY_COUNTY_COLUMN_CANDIDATES
                    if name in boundary
                ),
                None,
            )
        if detected_column is None or detected_column not in boundary.columns:
            available = ", ".join(map(str, boundary.columns))
            raise ValueError(
                "無法辨識界線圖層的縣市名稱欄位。請用 "
                "--boundary-county-column 指定；"
                f"目前欄位：{available}"
            )

        matches = boundary[detected_column].astype("string").str.strip().eq(
            county_name
        )
        if matches.any():
            if encoding != "UTF-8":
                print(f"界線檔 {path.name} 使用 {encoding} 編碼讀取。")
            return boundary.loc[matches].copy()

        last_values = (
            boundary[detected_column]
            .dropna()
            .astype(str)
            .unique()[:12]
            .tolist()
        )

    details = f"最後讀到的欄位值：{', '.join(last_values)}"
    if read_errors:
        details += f"；讀取錯誤：{' | '.join(read_errors)}"
    field_name = county_column if county_column is not None else "COUNTYNAME"
    raise ValueError(
        f"欄位 {field_name!r} 找不到 {county_name!r}。"
        "程式已嘗試 UTF-8、CP950 與 Big5；請確認 DBF 編碼。"
        f"{details}"
    )


def polygon_components(geometry: object) -> list[Polygon]:
    """Flatten polygonal parts from Polygon, MultiPolygon, or collections."""

    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, (MultiPolygon, GeometryCollection)):
        parts: list[Polygon] = []
        for component in geometry.geoms:
            parts.extend(polygon_components(component))
        return parts
    return []


def retain_near_mainland(geometry: object, mainland: Polygon, max_distance: float):
    """Keep polygon parts near the largest connected land polygon."""

    retained = [
        part
        for part in polygon_components(geometry)
        if part.distance(mainland) <= max_distance
    ]
    if not retained:
        return None
    return unary_union(retained)


def assign_station_districts(
    points: gpd.GeoDataFrame,
    districts: gpd.GeoDataFrame,
) -> tuple[int, int]:
    """Attach each station's district name using point-in-polygon matching."""

    name_column = next(
        (name for name in DISTRICT_NAME_COLUMN_CANDIDATES if name in districts),
        None,
    )
    if name_column is None:
        available = ", ".join(map(str, districts.columns))
        raise ValueError(
            "找不到區名欄位；請確認鄉鎮市區界線含 TOWNNAME 欄位。"
            f"目前欄位：{available}"
        )

    district_polygons: list[tuple[str, Polygon]] = []
    for _, row in districts.iterrows():
        if pd.isna(row[name_column]):
            continue
        district_name = str(row[name_column]).strip()
        if not district_name:
            continue
        district_polygons.extend(
            (district_name, polygon)
            for polygon in polygon_components(row.geometry)
        )
    if not district_polygons:
        raise ValueError("區界線圖層沒有可用的區名或面狀圖徵。")

    assigned_names: list[str | None] = []
    nearest_matches = 0
    unmatched = 0
    nearest_limit_m = 500.0
    for point in points.geometry:
        interiors = [
            name for name, polygon in district_polygons if polygon.contains(point)
        ]
        matches = interiors or [
            name for name, polygon in district_polygons if polygon.covers(point)
        ]
        if matches:
            # On an exact shared boundary either polygon may cover the point;
            # sort to make the choice stable between runs.
            assigned_names.append(sorted(set(matches))[0])
            continue

        nearest_name, nearest_polygon = min(
            district_polygons,
            key=lambda item: (item[1].distance(point), item[0]),
        )
        if nearest_polygon.distance(point) <= nearest_limit_m:
            assigned_names.append(nearest_name)
            nearest_matches += 1
        else:
            assigned_names.append(None)
            unmatched += 1

    points["district_name"] = pd.Series(
        assigned_names, index=points.index, dtype="string"
    )
    return nearest_matches, unmatched


def annotate_edge_distances(
    ax: plt.Axes, points: gpd.GeoDataFrame, edges: pd.DataFrame,
) -> None:
    """Place readable distance labels alongside edges, avoiding existing labels."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    point_scale = ax.figure.dpi / 72
    occupied = [text.get_window_extent(renderer).padded(2 * point_scale) for text in ax.texts]
    for point in points.geometry:
        x, y = ax.transData.transform((point.x, point.y))
        radius = 7 * point_scale
        occupied.append(Bbox.from_bounds(x - radius, y - radius, 2 * radius, 2 * radius))
    positions = points.set_index("site_id").geometry
    axes_box = ax.get_window_extent(renderer)
    # Short edges have less room for labels, so place them first.
    for edge in edges.sort_values("distance_km", kind="stable").itertuples(index=False):
        source, target = positions.loc[edge.source_site_id], positions.loc[edge.target_site_id]
        dx, dy = target.x - source.x, target.y - source.y
        angle = (math.degrees(math.atan2(dy, dx)) + 90) % 180 - 90
        radians = math.radians(angle)
        annotation = ax.annotate(
            f"{edge.distance_km:.1f}", (source.x + dx / 2, source.y + dy / 2),
            xytext=(0, 0), textcoords="offset points", ha="center", va="center",
            rotation=angle, rotation_mode="anchor", fontsize=6, color="#405b6b",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.6},
            zorder=4.5,
        )
        annotation.set_in_layout(False)
        best = None
        for offset in (4, -4, 8, -8, 12, -12, 18, -18):
            for fraction in (0.5, 0.35, 0.65, 0.25, 0.75, 0.15, 0.85):
                anchor = (source.x + fraction * dx, source.y + fraction * dy)
                displacement = (-offset * math.sin(radians), offset * math.cos(radians))
                annotation.xy = anchor
                annotation.set_position(displacement)
                box = annotation.get_window_extent(renderer).padded(2 * point_scale)
                if not (axes_box.contains(box.x0, box.y0) and axes_box.contains(box.x1, box.y1)):
                    continue
                overlap = 0.0
                for previous in occupied:
                    intersection = Bbox.intersection(box, previous)
                    if intersection is not None:
                        overlap += intersection.width * intersection.height
                if best is None or overlap < best[0]:
                    best = (overlap, anchor, displacement, box)
                if overlap == 0:
                    break
            if best is not None and best[0] == 0:
                break
        if best is not None:
            _, annotation.xy, displacement, box = best
            annotation.set_position(displacement)
            occupied.append(box)


def plot_map(
    stations: pd.DataFrame,
    boundary: gpd.GeoDataFrame,
    districts: gpd.GeoDataFrame,
    station_crs: str,
    map_crs: str,
    output_path: Path,
    dpi: int,
    label_stations: bool,
    offshore_cutoff_km: float,
    edges: pd.DataFrame | None = None,
    connect_stations: bool = True,
    edge_alpha: float = 0.25,
    edge_linewidth: float = 0.8,
    label_distances: bool = True,
) -> None:
    try:
        projected_districts = districts.to_crs(map_crs)
        points = gpd.GeoDataFrame(
            stations.copy(),
            geometry=gpd.points_from_xy(
                stations["twd97_lon"], stations["twd97_lat"]
            ),
            crs=station_crs,
        ).to_crs(map_crs)
    except Exception as exc:
        raise ValueError(
            f"座標轉換失敗，請確認測站 CRS（{station_crs}）及界線圖層 CRS。"
        ) from exc

    points["site_id"] = points["site_id"].map(normalize_station_id)
    if edges is None:
        edges = build_station_graph(stations, station_crs)

    district_parts = [
        part
        for geometry in projected_districts.geometry
        for part in polygon_components(geometry)
    ]
    if not district_parts:
        raise ValueError("鄉鎮市區界線圖層中沒有可繪製的面狀圖徵。")

    # Kaohsiung's administrative data includes detached offshore geometry.
    # Identify the largest connected land polygon, then keep all district
    # polygon parts within a reasonable distance of it (including Cijin and
    # nearby coastal islets) so remote islands do not dominate the map extent.
    mainland = max(polygon_components(unary_union(district_parts)), key=lambda p: p.area)
    cutoff_m = offshore_cutoff_km * 1000
    projected_districts = projected_districts.copy()
    projected_districts.geometry = projected_districts.geometry.apply(
        lambda geometry: retain_near_mainland(geometry, mainland, cutoff_m)
    )
    projected_districts = projected_districts.loc[
        projected_districts.geometry.notna() & ~projected_districts.geometry.is_empty
    ].copy()
    if projected_districts.empty:
        raise ValueError("套用主圖範圍後沒有可繪製的高雄市行政區。")

    nearest_matches, unmatched = assign_station_districts(
        points, projected_districts
    )
    if nearest_matches:
        print(
            f"注意：{nearest_matches} 個測站未落在區界多邊形內，"
            "改以 500 公尺內最近的行政區標示。"
        )
    if unmatched:
        print(f"警告：{unmatched} 個測站無法對應行政區，標籤將顯示未判定。")

    # Reuse the county outline if available, but trim its remote polygon parts
    # with the same mainland focus rule. Fall back to the dissolved districts.
    projected_boundary = boundary.to_crs(map_crs).copy()
    projected_boundary.geometry = projected_boundary.geometry.apply(
        lambda geometry: retain_near_mainland(geometry, mainland, cutoff_m)
    )
    projected_boundary = projected_boundary.loc[
        projected_boundary.geometry.notna() & ~projected_boundary.geometry.is_empty
    ].copy()
    if projected_boundary.empty:
        outline_geometry = unary_union(projected_districts.geometry.tolist())
    else:
        outline_geometry = unary_union(projected_boundary.geometry.tolist())
    city_outline = gpd.GeoDataFrame(
        geometry=[outline_geometry], crs=map_crs
    )

    min_x, min_y, max_x, max_y = projected_districts.total_bounds
    width = max_x - min_x
    height = max_y - min_y
    if width <= 0 or height <= 0:
        raise ValueError("高雄市界線範圍無效，無法繪圖。")

    outside = (
        (points.geometry.x < min_x)
        | (points.geometry.x > max_x)
        | (points.geometry.y < min_y)
        | (points.geometry.y > max_y)
    )
    if outside.any():
        print(
            f"警告：{int(outside.sum())} 個測站座標落在高雄市界線的外接範圍之外；"
            "請檢查座標欄位與 CRS。"
        )

    plt.rcParams.update(
        {
            "font.sans-serif": [
                "Microsoft JhengHei",
                "Microsoft YaHei",
                "Noto Sans CJK TC",
                "SimHei",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
        }
    )
    fig, ax = plt.subplots(figsize=(8, 9), constrained_layout=True)
    projected_districts.plot(
        ax=ax,
        facecolor="#f5f7fa",
        edgecolor="#aab4c0",
        linewidth=0.55,
        zorder=1,
    )
    city_outline.boundary.plot(
        ax=ax,
        color="#586174",
        linewidth=1.25,
        zorder=2,
    )
    if connect_stations and not edges.empty:
        positions = points.set_index("site_id").geometry
        segments = []
        for edge in edges.itertuples(index=False):
            source = positions.loc[edge.source_site_id]
            target = positions.loc[edge.target_site_id]
            segments.append([(source.x, source.y), (target.x, target.y)])
        ax.add_collection(LineCollection(
            segments, colors="#536b7a", linewidths=edge_linewidth,
            linestyles="--", alpha=edge_alpha, zorder=2.5,
            label="測站全連接圖（權重：距離 km）",
        ))
    points.plot(
        ax=ax,
        color="#d55e00",
        edgecolor="white",
        linewidth=0.7,
        markersize=38,
        zorder=3,
        label="測站",
    )

    if label_stations:
        for row in points.itertuples():
            district_name = row.district_name
            if pd.isna(district_name):
                label = f"{row.site_name}"
            else:
                label = f"{row.site_name}"
            ax.annotate(
                label,
                (row.geometry.x, row.geometry.y),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=7.5,
                color="#263238",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
                zorder=4,
            )

    ax.set_xlim(min_x - width * 0.06, max_x + width * 0.06)
    ax.set_ylim(min_y - height * 0.06, max_y + height * 0.06)
    ax.set_aspect("equal")
    ax.set_title(
        f"高雄市各區界線與測站位置（{len(projected_districts)} 區、{len(points)} 站）",
        pad=12,
        fontsize=14,
    )
    ax.legend(loc="best", frameon=True)
    ax.set_axis_off()
    if connect_stations and label_distances and not edges.empty:
        annotate_edge_distances(ax, points, edges)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.dpi <= 0:
        raise ValueError("--dpi 必須是正整數。")
    if args.offshore_cutoff_km < 0:
        raise ValueError("--offshore-cutoff-km 不可小於 0。")
    if not math.isfinite(args.edge_alpha) or not 0 <= args.edge_alpha <= 1:
        raise ValueError("--edge-alpha 必須介於 0 與 1 之間。")
    if not math.isfinite(args.edge_linewidth) or args.edge_linewidth <= 0:
        raise ValueError("--edge-linewidth 必須是有限正數。")

    stations, files = read_station_csvs(args.input_dir)
    stations = filter_station_frame(stations, load_config(args.config), "site_id")
    if stations.empty:
        raise ValueError("月資料中沒有參數檔指定的測站。")
    edges = build_station_graph(stations, args.station_crs)
    boundary = read_kaohsiung_boundary(
        args.boundary,
        args.boundary_county_column,
        args.boundary_county_name,
    )
    districts = read_kaohsiung_boundary(
        args.district_boundary,
        args.boundary_county_column,
        args.boundary_county_name,
    )
    plot_map(
        stations=stations,
        boundary=boundary,
        districts=districts,
        station_crs=args.station_crs,
        map_crs=args.map_crs,
        output_path=args.output,
        dpi=args.dpi,
        label_stations=args.label_stations,
        offshore_cutoff_km=args.offshore_cutoff_km,
        edges=edges,
        connect_stations=args.connect_stations,
        edge_alpha=args.edge_alpha,
        edge_linewidth=args.edge_linewidth,
        label_distances=args.label_distances,
    )
    edge_output = args.output.with_name(f"{args.output.stem}_edges.csv")
    edges.to_csv(edge_output, index=False, encoding="utf-8-sig", float_format="%.9f")

    print(f"讀取月資料：{len(files)} 個 CSV")
    print(f"繪製測站：{len(stations)} 個")
    print(f"全連接圖：{len(edges)} 條無向邊，權重為測站間距離（km）")
    print(f"繪製行政區：{len(districts)} 個（主圖已排除遠端離島區塊）")
    print(f"地圖已儲存：{args.output.resolve()}")
    print(f"邊權重已儲存：{edge_output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"錯誤：{exc}") from exc
