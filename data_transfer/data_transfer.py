from bemio.io.aqwa import read as read_aqwa

hydro_file = r"D:\AQWA\case1\analysis.AH1"
list_file  = r"D:\AQWA\case1\analysis.LIS"

aqwa_obj = read_aqwa(hydro_file=hydro_file, list_file=list_file, scale=False)

# 读取结果在 aqwa_obj.body 里：每个 body 是一个 HydrodynamicData
print(aqwa_obj.body.keys())
print(aqwa_obj.body[0])
