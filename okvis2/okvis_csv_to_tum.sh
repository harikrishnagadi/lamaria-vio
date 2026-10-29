#!/bin/sh
# OKVIS2 final_trajectory.csv (t_ns, p_WS xyz, q_WS xyzw, ...) -> TUM (t_s tx ty tz qx qy qz qw)
# usage: okvis_csv_to_tum.sh in.csv out.tum
awk -F', *' 'NR>1 && NF>=8 { printf "%d.%09d %s %s %s %s %s %s %s\n", substr($1,1,length($1)-9), substr($1,length($1)-8), $2,$3,$4,$5,$6,$7,$8 }' "$1" > "$2"
