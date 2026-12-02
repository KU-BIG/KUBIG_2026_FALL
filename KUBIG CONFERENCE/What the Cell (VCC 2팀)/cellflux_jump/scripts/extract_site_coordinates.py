"""Extract one site's public cell/nucleus centers with bounded remote reads."""
import csv, json, math
from query_remote_plate import connect, OUT, URL, SIZE

def main(well="I17", site=1, out=OUT, plate="BR00117011"):
    vfs, db = connect()
    report = {"url":URL,"file_bytes":SIZE,"plate":plate,"well":well,"site":site,"query_plans":[],"status":"started","released_id_mapping_verified":False}
    try:
        sql = "SELECT TableNumber, ImageNumber, Metadata_Plate, Metadata_Well, Metadata_Site FROM Image INDEXED BY plate_well_image_idx WHERE Metadata_Plate=? AND Metadata_Well=?"
        args = (plate,well)
        plan = list(db.execute("EXPLAIN QUERY PLAN "+sql,args)); report["query_plans"].append(plan)
        assert any("SEARCH" in x[3] for x in plan)
        images = list(db.execute(sql,args)); report["well_image_count"] = len(images)
        selected = [r for r in images if r[4]==site]
        assert len(selected)==1, selected
        image = selected[0]; report["image_key"] = list(image)
        records = []
        for table,index in [("Cells","table_image_object_cells_idx"),("Nuclei","table_image_object_nuclei_idx")]:
            sql = f"SELECT ObjectNumber, {table}_Location_Center_X, {table}_Location_Center_Y FROM {table} INDEXED BY {index} WHERE TableNumber=? AND ImageNumber=?"
            args = image[:2]
            plan = list(db.execute("EXPLAIN QUERY PLAN "+sql,args)); report["query_plans"].append(plan)
            assert any("SEARCH" in x[3] for x in plan)
            rows = list(db.execute(sql,args))
            assert len({r[0] for r in rows})==len(rows)
            for obj,x,y in rows:
                assert math.isfinite(x) and math.isfinite(y) and 0<=x<1080 and 0<=y<1080
                records.append({"plate":image[2],"well":image[3],"site":site,"table_number":image[0],"image_number":image[1],"object_type":table,"object_number":obj,"center_x":x,"center_y":y,"geometric_256_margin_pass":128<=x<952 and 128<=y<952})
        assert records
        with (out/"site_cell_centers.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator=chr(10));w.writeheader();w.writerows(records)
        report["counts"] = {t:sum(r["object_type"]==t for r in records) for t in ["Cells","Nuclei"]}
        report["geometric_256_margin_counts"] = {t:sum(r["object_type"]==t and r["geometric_256_margin_pass"] for r in records) for t in ["Cells","Nuclei"]}
        report["status"] = "passed"
    except Exception as e:
        report["status"]="failed"; report["error"]=str(e); raise
    finally:
        report.update(downloaded_bytes=vfs.file.bytes,requests=vfs.file.requests,etag=vfs.file.etag)
        (out/"coordinate_extraction.json").write_text(json.dumps(report,indent=2)+chr(10))
        print(json.dumps(report,indent=2))
if __name__=="__main__": main()
