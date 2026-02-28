from bemio.io.aqwa import read as read_aqwa   # Import AQWA module
import sys

# Read data from a AQWA .lis file into the aqwa_data object
aqwa_data_obj = read_aqwa(hydro_file='$BEMIO_SOURCE/tutorials/aqwa/aqwa_example_data.AH1', list_file="$BEMIO_SOURCE/tutorials/aqwa/aqwa_example_data.LIS")