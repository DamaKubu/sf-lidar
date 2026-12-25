"""Downloads the public DataSF tables used by the citywide and crossing scripts into DATA_DIR/out/citywide/raw/<name>/."""
import urllib.parse
import urllib.request

from settings import DATA_DIR

RAW = DATA_DIR / "out" / "citywide" / "raw"
USER_AGENT = "lidar-research-client"
TIMEOUT_S = 90
TRIES = 4
TABLES = {
    "streets": ("3psu-pn9h", "geojson", {"$select": "cnn,streetname,st_type,classcode,oneway,active,jurisdiction,layer,f_node_cnn,t_node_cnn,nhood,line", "$where": "active=true"}),
    "speed_limits": ("3t7b-gebn", "csv", {"$select": "cnn,street,st_type,speedlimit,schoolzone,status"}),
    "speed_compliance_2016": ("wytw-dqq4", "csv", {"$select": "cnn,streetname,speed_limit,over_pct,o_5_mph_pct,speed_avg,speed_o_avg,spd_5_o_avg"}),
    "sidewalk_widths_2014": ("4g86-grxu", "csv", {"$select": "cnn,street,st_type,class,width_min,width_reco,sidewalk_f,side"}),
    "row_polygons_2014": ("h8n7-e4ns", "csv", {"$select": "cnn,shape_area,shape_leng,distance"}),
    "hin_2024": ("enwt-3u8m", "csv", {"$select": "cnn_sgmt_pkey,full_street_name,class_code,duel_car_way_yn,corrected_length_miles"}),
    "bike_network": ("ygmz-vaxd", "csv", {"$select": "cnn,streetname,facility_t,barrier,buffered,raised,sharrow,install_yr"}),
    "arterials": ("3wks-ifmi", "csv", {"$select": "cnn,streetname,layer"}),
    "curb_ramps": ("ch9w-7kih", "csv", {"$select": "locid,cnn,curbreturnloc,positiononreturn,latitude,longitude,crexist,crpossible,conditionscore"}),
    "crashes_injury": ("ubvf-ztfx", "csv", {"$select": "unique_id,cnn_intrsctn_fkey,cnn_sgmt_fkey,collision_date,accident_year,collision_severity,dph_col_grp,dph_col_grp_description,number_killed,number_injured,primary_rd,secondary_rd,intersection,tb_latitude,tb_longitude"}),
    "traffic_signals": ("ybh5-27n2", "csv", {}),
}


def main():
    for name, (table, kind, query) in TABLES.items():
        folder = RAW / name
        folder.mkdir(parents=True, exist_ok=True)
        query = {**query, "$limit": "200000"}
        url = f"https://data.sfgov.org/resource/{table}.{kind}?{urllib.parse.urlencode(query)}"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        body = download(request)
        (folder / f"data.{kind}").write_bytes(body)
        print(name, len(body), "bytes")


def download(request):
    for attempt in range(TRIES):
        try:
            return urllib.request.urlopen(request, timeout=TIMEOUT_S).read()
        except OSError as error:
            print("retry", attempt + 1, error)
    raise RuntimeError(f"could not download {request.full_url}")


if __name__ == "__main__":
    main()
