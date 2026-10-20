
## pair shared (2 seeds)

| kind | A: base probe | fork A | fork A' | B: base probe | fork B | joint A | joint B |
|---|---|---|---|---|---|---|---|
| trit-f0 | 74.2 | 92.2 | 91.7 | 78.0 | 94.4 | 92.3 | 94.1 |
| trit-f0-slow | 73.8 | 91.3 | 92.0 | 75.8 | 93.3 | 91.3 | 93.2 |
| trit-f5 | 75.2 | 93.4 | 93.1 | 81.3 | 95.2 | 93.3 | 94.4 |
| latent | 71.8 | 94.2 | 93.3 | 75.4 | 94.9 | 93.6 | 95.0 |
| float | 71.0 | 94.8 | 94.5 | 76.0 | 95.5 | 94.0 | 95.8 |

| kind | space/method | gain kept A / B (%) | A+A' merge, kept on A (%) | re-probed merge A / B (%) |
|---|---|---|---|---|
| trit-f0 | trit-space/avg | -37 / 9 | 39 | 61 / 78 |
| trit-f0 | trit-space/task,w=1.0 | -126 / -72 | -49 |  |
| trit-f0 | trit-space/task,w=0.7 | -48 / 5 | 15 |  |
| trit-f0 | trit-space/ties | -123 / -60 | -35 | 40 / 52 |
| trit-f0 | lam/avg | -45 / -17 | 17 | 59 / 74 |
| trit-f0 | lam/task,w=1.0 | -100 / -37 | -51 |  |
| trit-f0 | lam/task,w=0.7 | -56 / -18 | 1 |  |
| trit-f0 | lam/ties | -107 / -48 | -53 | 35 / 56 |
| trit-f0 | lam/ties,density=0.2 | -82 / -48 | 9 |  |
| trit-f0 | lam/ties,density=0.2,w=1.5 | -82 / -48 | 9 |  |
| trit-f0 | lamh/avg | -35 / 1 | 41 | 63 / 77 |
| trit-f0 | lamh/task,w=1.0 | -96 / -37 | -39 |  |
| trit-f0 | lamh/task,w=0.7 | -41 / 2 | 12 |  |
| trit-f0 | lamh/ties | -93 / -39 | -43 | 41 / 57 |
| trit-f0 | lamh/ties,density=0.2 | -98 / -46 | -27 |  |
| trit-f0 | lamh/ties,density=0.2,w=1.5 | -103 / -51 | -32 |  |
| trit-f0 | trit-space/reencode_A | 100 / - |  |  |
| trit-f0 | lam/reencode_A | 46 / - |  |  |
| trit-f0-slow | trit-space/avg | 3 / 16 | 72 | 68 / 75 |
| trit-f0-slow | trit-space/task,w=1.0 | -88 / -38 | -42 |  |
| trit-f0-slow | trit-space/task,w=0.7 | -23 / 24 | 45 |  |
| trit-f0-slow | trit-space/ties | -64 / -22 | -13 | 26 / 52 |
| trit-f0-slow | lam/avg | 11 / 32 | 43 | 74 / 72 |
| trit-f0-slow | lam/task,w=1.0 | -67 / -18 | -9 |  |
| trit-f0-slow | lam/task,w=0.7 | -5 / 26 | 35 |  |
| trit-f0-slow | lam/ties | -76 / -31 | 3 | 43 / 57 |
| trit-f0-slow | lam/ties,density=0.2 | -89 / -39 | -12 |  |
| trit-f0-slow | lam/ties,density=0.2,w=1.5 | -89 / -39 | -12 |  |
| trit-f0-slow | lamh/avg | 4 / 16 | 73 | 71 / 77 |
| trit-f0-slow | lamh/task,w=1.0 | -71 / -24 | -5 |  |
| trit-f0-slow | lamh/task,w=0.7 | -16 / 20 | 43 |  |
| trit-f0-slow | lamh/ties | -65 / -19 | 20 | 36 / 58 |
| trit-f0-slow | lamh/ties,density=0.2 | -69 / -22 | 16 |  |
| trit-f0-slow | lamh/ties,density=0.2,w=1.5 | -97 / -45 | -10 |  |
| trit-f0-slow | trit-space/reencode_A | 100 / - |  |  |
| trit-f0-slow | lam/reencode_A | 79 / - |  |  |
| trit-f5 | trit-space/avg | 26 / 42 | 79 | 78 / 82 |
| trit-f5 | trit-space/task,w=1.0 | -40 / -4 | 68 |  |
| trit-f5 | trit-space/task,w=0.7 | -10 / 28 | 77 |  |
| trit-f5 | trit-space/ties | -24 / 6 | 75 | 66 / 66 |
| trit-f5 | lam/avg | -11 / 2 | 53 | 72 / 73 |
| trit-f5 | lam/task,w=1.0 | -51 / -46 | -3 |  |
| trit-f5 | lam/task,w=0.7 | -13 / -9 | 40 |  |
| trit-f5 | lam/ties | -6 / -20 | 55 | 69 / 70 |
| trit-f5 | lam/ties,density=0.2 | -23 / -17 | 60 |  |
| trit-f5 | lam/ties,density=0.2,w=1.5 | -40 / -28 | 46 |  |
| trit-f5 | lamh/avg | 26 / 36 | 80 | 80 / 81 |
| trit-f5 | lamh/task,w=1.0 | -24 / 3 | 63 |  |
| trit-f5 | lamh/task,w=0.7 | -3 / 22 | 81 |  |
| trit-f5 | lamh/ties | -1 / 7 | 69 | 70 / 77 |
| trit-f5 | lamh/ties,density=0.2 | -7 / 9 | 71 |  |
| trit-f5 | lamh/ties,density=0.2,w=1.5 | -46 / -19 | 40 |  |
| trit-f5 | trit-space/reencode_A | 100 / - |  |  |
| trit-f5 | lam/reencode_A | 59 / - |  |  |
| latent | latent/avg | 41 / 72 | 78 | 78 / 88 |
| latent | latent/task,w=1.0 | 30 / 48 | 56 |  |
| latent | latent/task,w=0.7 | 37 / 66 | 81 |  |
| latent | latent/ties | 45 / 62 | 79 | 81 / 84 |
| latent | latent/ties,density=0.2 | 38 / 37 | 65 |  |
| latent | latent/ties,density=0.2,w=1.5 | 26 / 32 | 56 |  |
| latent | latent/reencode_A | 100 / - |  |  |
| float | float/avg | 28 / 47 | 83 | 72 / 79 |
| float | float/task,w=1.0 | 21 / 47 | 68 |  |
| float | float/task,w=0.7 | 33 / 53 | 83 |  |
| float | float/ties | 23 / 56 | 81 | 77 / 79 |
| float | float/ties,density=0.2 | 30 / 47 | 65 |  |
| float | float/ties,density=0.2,w=1.5 | 11 / 31 | 50 |  |
| float | float/reencode_A | 100 / - |  |  |

| kind | space | task-vector statistics |
|---|---|---|
| trit-f0 | trit-space | cos_AA2=0.448, cos_AB=0.443, norm_rel_A=1.3, moved_A=0.572, moved_B=0.583, both_AB=0.345, conflict_AB=0.0576, both_AA2=0.347, agree_AA2=0.184, agree_AA2_given_A=0.322, agree_AB_given_A=0.317, agree_chance=0.147, flips_A=3.49e+05 |
| trit-f0 | lam | cos_AA2=0.206, cos_AB=0.196, norm_rel_A=1.86, moved_A=0.857, moved_B=0.866, top20_both_AB=0.0981, top20_conflict_AB=0.022, lam_trit_mismatch_A=0.111 |
| trit-f0-slow | trit-space | cos_AA2=0.339, cos_AB=0.323, norm_rel_A=1.08, moved_A=0.459, moved_B=0.436, both_AB=0.229, conflict_AB=0.052, both_AA2=0.241, agree_AA2=0.125, agree_AA2_given_A=0.271, agree_AB_given_A=0.251, agree_chance=0.138, flips_A=1.07e+05 |
| trit-f0-slow | lam | cos_AA2=0.177, cos_AB=0.155, norm_rel_A=1.38, moved_A=0.737, moved_B=0.714, top20_both_AB=0.0768, top20_conflict_AB=0.0214, lam_trit_mismatch_A=0.121 |
| trit-f5 | trit-space | cos_AA2=0.436, cos_AB=0.311, norm_rel_A=0.707, moved_A=0.19, moved_B=0.195, both_AB=0.0868, conflict_AB=0.0182, both_AA2=0.103, agree_AA2=0.0646, agree_AA2_given_A=0.34, agree_AB_given_A=0.247, agree_chance=0.0588, flips_A=6.89e+04 |
| trit-f5 | lam | cos_AA2=0.322, cos_AB=0.182, norm_rel_A=0.977, moved_A=0.968, moved_B=0.955, top20_both_AB=0.0882, top20_conflict_AB=0.031, lam_trit_mismatch_A=0.0501 |
| latent | latent | cos_AA2=0.306, cos_AB=0.0727, norm_rel_A=0.653, moved_A=0.999, moved_B=0.999, top20_both_AB=0.0714, top20_conflict_AB=0.0307 |
| float | float | cos_AA2=0.195, cos_AB=0.0721, norm_rel_A=0.536, moved_A=1, moved_B=1, top20_both_AB=0.0719, top20_conflict_AB=0.0327 |

| kind | path | acc x-task t=0..1 ; y-task t=0..1 |
|---|---|---|
| trit-f0 | lam/AB | 82 83 84 80 75 66 56 50 44 39 33 ; 51 52 55 60 67 75 83 86 88 88 89 || continuous: 79 80 80 78 74 66 58 52 46 40 37 ; 46 49 55 62 72 79 85 87 88 88 88 |
| trit-f0 | lam/AA2 | 82 83 82 83 79 77 74 66 62 57 47 ; 57 61 62 67 70 73 80 85 87 87 87 || continuous: 79 80 81 81 80 78 77 74 68 62 57 ; 58 62 67 70 73 77 81 82 83 82 82 |
| trit-f0-slow | lam/AB | 88 87 85 86 82 76 63 52 40 40 34 ; 46 48 50 62 73 81 88 88 90 90 91 || continuous: 86 87 86 85 81 74 60 47 38 34 33 ; 50 52 57 64 73 80 85 87 88 88 88 |
| trit-f0-slow | lam/AA2 | 88 87 87 86 86 81 78 74 75 74 70 ; 65 71 71 73 80 82 84 87 89 90 89 || continuous: 86 86 87 87 86 83 79 75 71 68 64 ; 73 75 77 79 81 82 84 86 87 87 87 |
| trit-f5 | lam/AB | 86 86 86 85 80 73 64 58 49 46 42 ; 49 51 54 64 76 82 86 89 91 92 92 || continuous: 72 72 72 71 68 64 59 55 52 47 40 ; 46 50 55 60 66 71 76 79 80 81 80 |
| trit-f5 | lam/AA2 | 86 87 87 87 87 85 84 82 82 80 79 ; 72 75 78 83 86 88 89 89 89 88 87 || continuous: 72 73 74 74 74 74 73 72 70 68 64 ; 66 68 70 72 74 76 76 76 75 74 72 |
| latent | latent/AB | 94 94 93 90 86 81 74 65 57 49 42 ; 58 64 72 80 86 90 92 93 94 94 95 |
| latent | latent/AA2 | 94 94 93 92 91 89 87 86 86 85 78 ; 86 87 88 88 89 90 91 91 92 93 93 |
| float | float/AB | 95 94 93 92 87 77 65 55 48 42 38 ; 54 56 62 68 78 86 91 94 95 96 96 |
| float | float/AA2 | 95 94 94 94 92 91 88 84 77 69 62 ; 71 73 76 79 84 89 91 93 94 94 95 |

| kind | what | p | random-mask gain kept (%) | scaled-delta gain kept (%) |
|---|---|---|---|---|
| trit-f0 | partial_A | 0.25 | -88 | -159 |
| trit-f0 | partial_A | 0.5 | -7 | -21 |
| trit-f0 | partial_A | 0.75 | 57 | 62 |
| trit-f0 | partial_A | 0.9 | 89 | 64 |
| trit-f0 | partial_A | 1.0 | 100 | 64 |
| trit-f0 | consensus A∩A' |  | -14 |  |
| trit-f0-slow | partial_A | 0.25 | -74 | -125 |
| trit-f0-slow | partial_A | 0.5 | -9 | -23 |
| trit-f0-slow | partial_A | 0.75 | 37 | 51 |
| trit-f0-slow | partial_A | 0.9 | 88 | 59 |
| trit-f0-slow | partial_A | 1.0 | 100 | 59 |
| trit-f0-slow | consensus A∩A' |  | -1 |  |
| trit-f5 | partial_A | 0.25 | -63 | -134 |
| trit-f5 | partial_A | 0.5 | 22 | -54 |
| trit-f5 | partial_A | 0.75 | 82 | 34 |
| trit-f5 | partial_A | 0.9 | 94 | 51 |
| trit-f5 | partial_A | 1.0 | 100 | 67 |
| trit-f5 | consensus A∩A' |  | 15 |  |
| latent | partial_A | 0.25 | -34 | 8 |
| latent | partial_A | 0.5 | 51 | 71 |
| latent | partial_A | 0.75 | 90 | 93 |
| latent | partial_A | 0.9 | 97 | 98 |
| latent | partial_A | 1.0 | 100 | 100 |
| float | partial_A | 0.25 | 23 | 29 |
| float | partial_A | 0.5 | 75 | 82 |
| float | partial_A | 0.75 | 96 | 98 |
| float | partial_A | 0.9 | 98 | 100 |
| float | partial_A | 1.0 | 100 | 100 |

| kind | A vs B identity (L1/L2) | base vs base2 identity | sep. bases avg | sep. task | aligned avg | aligned task |
|---|---|---|---|---|---|---|
| trit-f0 | 0.09/0.02 | 0.00/0.02 | -47 / -23 | -53 / -158 | 3 / 11 | -66 / -130 |
| trit-f0-slow | 0.79/0.46 | 0.02/0.06 | -77 / -7 | -28 / -98 | -40 / -9 | -88 / -125 |
| trit-f5 | 1.00/0.97 | 0.00/0.00 | -81 / -35 | 35 / -248 | 14 / 15 | 26 / -154 |
| latent | 1.00/1.00 | 0.02/0.02 | -48 / 6 | 28 / -59 | 25 / 24 | 42 / 3 |
| float | 1.00/1.00 | 0.03/0.04 | -25 / -1 | 12 / -94 | 16 / 6 | 34 / -53 |

| kind | path | re-probed acc at t = 0, .2, .5, .8, 1 |
|---|---|---|
| trit-f0 | lam/AB | p_x: 91 91 84 82 81; p_y: 87 87 90 93 93; cp_x: 91 91 86 84 82 |
| trit-f0 | lam/AA2 | p_x: 91 92 90 93 93; cp_x: 91 92 91 92 93 |
| trit-f0-slow | lam/AB | p_x: 90 90 87 79 78; p_y: 86 85 88 92 93; cp_x: 90 90 87 81 80 |
| trit-f0-slow | lam/AA2 | p_x: 90 90 89 92 91; cp_x: 90 90 91 92 92 |
| trit-f5 | lam/AB | p_x: 92 91 88 85 84; p_y: 86 86 92 94 94; cp_x: 87 87 86 84 83 |
| trit-f5 | lam/AA2 | p_x: 92 92 92 93 91; cp_x: 87 89 90 90 89 |
| latent | latent/AB | p_x: 94 94 90 84 83; p_y: 91 90 93 95 95 |
| latent | latent/AA2 | p_x: 94 94 92 93 94 |
| float | float/AB | p_x: 95 94 88 84 84; p_y: 90 90 92 95 96 |
| float | float/AA2 | p_x: 95 94 93 94 94 |

## pair shift (2 seeds)

| kind | A: base probe | fork A | fork A' | B: base probe | fork B | joint A | joint B |
|---|---|---|---|---|---|---|---|
| trit-f0 | 76.4 | 90.9 | 91.0 | 81.0 | 82.8 | 89.3 | 76.3 |
| trit-f0-slow | 77.2 | 90.7 | 90.1 | 81.1 | 84.2 | 88.9 | 85.7 |
| trit-f5 | 78.6 | 91.9 | 91.6 | 79.4 | 87.3 | 91.2 | 90.1 |
| latent | 77.4 | 91.8 | 93.1 | 83.3 | 88.5 | 91.3 | 87.6 |
| float | 75.2 | 93.3 | 92.9 | 81.3 | 90.1 | 92.4 | 88.7 |

| kind | space/method | gain kept A / B (%) | A+A' merge, kept on A (%) | re-probed merge A / B (%) |
|---|---|---|---|---|
| trit-f0 | trit-space/avg | -72 / -23750000804 | -29 | 82 / 850000067 |
| trit-f0 | trit-space/task,w=1.0 | -167 / -35450000921 | -214 |  |
| trit-f0 | trit-space/task,w=0.7 | -81 / -26450000809 | -74 |  |
| trit-f0 | trit-space/ties | -152 / -35600000957 | -190 | 65 / -1950000039 |
| trit-f0 | lam/avg | -42 / -28450000774 | -25 | 86 / 500000064 |
| trit-f0 | lam/task,w=1.0 | -116 / -36450000690 | -113 |  |
| trit-f0 | lam/task,w=0.7 | -62 / -35300000540 | -69 |  |
| trit-f0 | lam/ties | -129 / -35950000744 | -116 | 76 / -1599999983 |
| trit-f0 | lam/ties,density=0.2 | -216 / -32150000634 | -161 |  |
| trit-f0 | lam/ties,density=0.2,w=1.5 | -216 / -32150000634 | -161 |  |
| trit-f0 | lamh/avg | -78 / -22650000836 | -32 | 80 / 800000067 |
| trit-f0 | lamh/task,w=1.0 | -119 / -36250000874 | -136 |  |
| trit-f0 | lamh/task,w=0.7 | -46 / -31900000737 | -40 |  |
| trit-f0 | lamh/ties | -117 / -36900000949 | -111 | 78 / -1099999989 |
| trit-f0 | lamh/ties,density=0.2 | -180 / -36500000861 | -168 |  |
| trit-f0 | lamh/ties,density=0.2,w=1.5 | -185 / -36550000809 | -168 |  |
| trit-f0 | trit-space/reencode_A | 100 / - |  |  |
| trit-f0 | lam/reencode_A | 59 / - |  |  |
| trit-f0-slow | trit-space/avg | -56 / -1230 | 2 | 65 / 50 |
| trit-f0-slow | trit-space/task,w=1.0 | -167 / -1856 | -238 |  |
| trit-f0-slow | trit-space/task,w=0.7 | -78 / -1647 | -61 |  |
| trit-f0-slow | trit-space/ties | -153 / -1659 | -178 | 51 / -112 |
| trit-f0-slow | lam/avg | -38 / -1755 | 2 | 75 / 39 |
| trit-f0-slow | lam/task,w=1.0 | -155 / -1965 | -131 |  |
| trit-f0-slow | lam/task,w=0.7 | -54 / -1775 | -49 |  |
| trit-f0-slow | lam/ties | -135 / -1980 | -122 | 62 / -113 |
| trit-f0-slow | lam/ties,density=0.2 | -130 / -2119 | -152 |  |
| trit-f0-slow | lam/ties,density=0.2,w=1.5 | -130 / -2119 | -152 |  |
| trit-f0-slow | lamh/avg | -56 / -1216 | -1 | 65 / 69 |
| trit-f0-slow | lamh/task,w=1.0 | -118 / -1776 | -183 |  |
| trit-f0-slow | lamh/task,w=0.7 | -49 / -1745 | -45 |  |
| trit-f0-slow | lamh/ties | -122 / -1537 | -136 | 61 / -56 |
| trit-f0-slow | lamh/ties,density=0.2 | -135 / -1581 | -142 |  |
| trit-f0-slow | lamh/ties,density=0.2,w=1.5 | -193 / -1922 | -215 |  |
| trit-f0-slow | trit-space/reencode_A | 100 / - |  |  |
| trit-f0-slow | lam/reencode_A | 56 / - |  |  |
| trit-f5 | trit-space/avg | -28 / -390 | 14 | 71 / 101 |
| trit-f5 | trit-space/task,w=1.0 | -97 / -678 | -62 |  |
| trit-f5 | trit-space/task,w=0.7 | -83 / -601 | 2 |  |
| trit-f5 | trit-space/ties | -80 / -625 | -34 | 82 / 75 |
| trit-f5 | lam/avg | -130 / -845 | -45 | 62 / 40 |
| trit-f5 | lam/task,w=1.0 | -245 / -911 | -190 |  |
| trit-f5 | lam/task,w=0.7 | -147 / -852 | -85 |  |
| trit-f5 | lam/ties | -179 / -932 | -82 | 70 / -4 |
| trit-f5 | lam/ties,density=0.2 | -150 / -924 | -89 |  |
| trit-f5 | lam/ties,density=0.2,w=1.5 | -219 / -912 | -139 |  |
| trit-f5 | lamh/avg | -32 / -356 | 8 | 74 / 92 |
| trit-f5 | lamh/task,w=1.0 | -87 / -756 | -50 |  |
| trit-f5 | lamh/task,w=0.7 | -64 / -597 | -4 |  |
| trit-f5 | lamh/ties | -69 / -698 | -38 | 80 / 60 |
| trit-f5 | lamh/ties,density=0.2 | -79 / -602 | -38 |  |
| trit-f5 | lamh/ties,density=0.2,w=1.5 | -224 / -899 | -128 |  |
| trit-f5 | trit-space/reencode_A | 100 / - |  |  |
| trit-f5 | lam/reencode_A | 11 / - |  |  |
| latent | latent/avg | 18 / -390 | 41 | 78 / 99 |
| latent | latent/task,w=1.0 | 2 / -1001 | -37 |  |
| latent | latent/task,w=0.7 | 32 / -608 | 31 |  |
| latent | latent/ties | 10 / -1065 | 44 | 85 / 52 |
| latent | latent/ties,density=0.2 | -34 / -1148 | 29 |  |
| latent | latent/ties,density=0.2,w=1.5 | -63 / -1238 | -16 |  |
| latent | latent/reencode_A | 100 / - |  |  |
| float | float/avg | 16 / -358 | 2 | 73 / 82 |
| float | float/task,w=1.0 | 8 / -509 | -19 |  |
| float | float/task,w=0.7 | 21 / -423 | 6 |  |
| float | float/ties | 13 / -560 | -10 | 76 / 70 |
| float | float/ties,density=0.2 | -19 / -570 | 5 |  |
| float | float/ties,density=0.2,w=1.5 | -40 / -601 | -18 |  |
| float | float/reencode_A | 100 / - |  |  |

| kind | space | task-vector statistics |
|---|---|---|
| trit-f0 | trit-space | cos_AA2=0.452, cos_AB=0.382, norm_rel_A=1.33, moved_A=0.589, moved_B=0.45, both_AB=0.274, conflict_AB=0.0488, both_AA2=0.352, agree_AA2=0.189, agree_AA2_given_A=0.32, agree_AB_given_A=0.242, agree_chance=0.144, flips_A=4.01e+05 |
| trit-f0 | lam | cos_AA2=0.205, cos_AB=0.162, norm_rel_A=1.94, moved_A=0.879, moved_B=0.632, top20_both_AB=0.064, top20_conflict_AB=0.0139, lam_trit_mismatch_A=0.115 |
| trit-f0-slow | trit-space | cos_AA2=0.36, cos_AB=0.291, norm_rel_A=1.13, moved_A=0.487, moved_B=0.422, both_AB=0.208, conflict_AB=0.0462, both_AA2=0.261, agree_AA2=0.135, agree_AA2_given_A=0.278, agree_AB_given_A=0.213, agree_chance=0.139, flips_A=1.25e+05 |
| trit-f0-slow | lam | cos_AA2=0.188, cos_AB=0.128, norm_rel_A=1.46, moved_A=0.769, moved_B=0.644, top20_both_AB=0.0827, top20_conflict_AB=0.0256, lam_trit_mismatch_A=0.123 |
| trit-f5 | trit-space | cos_AA2=0.388, cos_AB=0.177, norm_rel_A=0.761, moved_A=0.214, moved_B=0.184, both_AB=0.0598, conflict_AB=0.0154, both_AA2=0.108, agree_AA2=0.0631, agree_AA2_given_A=0.295, agree_AB_given_A=0.141, agree_chance=0.0617, flips_A=7.68e+04 |
| trit-f5 | lam | cos_AA2=0.27, cos_AB=0.063, norm_rel_A=1.02, moved_A=0.969, moved_B=0.888, top20_both_AB=0.0578, top20_conflict_AB=0.0236, lam_trit_mismatch_A=0.0477 |
| latent | latent | cos_AA2=0.212, cos_AB=-0.0278, norm_rel_A=0.744, moved_A=0.999, moved_B=1, top20_both_AB=0.0654, top20_conflict_AB=0.0346 |
| float | float | cos_AA2=0.167, cos_AB=-0.0114, norm_rel_A=0.566, moved_A=1, moved_B=1, top20_both_AB=0.0671, top20_conflict_AB=0.0346 |

| kind | path | acc x-task t=0..1 ; y-task t=0..1 |
|---|---|---|
| trit-f0 | lam/AB | 85 85 85 84 80 70 49 38 23 16 16 ; 14 15 14 19 22 26 46 49 54 56 59 || continuous: 84 84 84 82 78 71 58 42 27 18 14 ; 14 15 15 19 28 42 49 49 47 44 42 |
| trit-f0 | lam/AA2 | 85 87 86 83 79 73 56 39 27 23 19 ; 17 25 28 37 52 67 79 83 85 87 86 || continuous: 84 85 86 85 82 76 62 44 31 22 16 ; 19 24 32 44 60 72 78 82 84 85 85 |
| trit-f0-slow | lam/AB | 85 85 85 83 77 72 57 48 30 23 19 ; 13 18 20 22 26 26 33 42 43 45 55 || continuous: 84 84 84 82 80 73 62 47 33 23 17 ; 14 16 20 23 26 28 32 34 35 34 31 |
| trit-f0-slow | lam/AA2 | 85 86 85 84 79 78 69 62 56 53 46 ; 44 51 55 62 71 77 83 85 87 88 86 || continuous: 84 84 84 83 81 77 73 66 56 48 42 ; 47 52 56 65 71 78 83 85 86 86 85 |
| trit-f5 | lam/AB | 80 80 80 78 71 62 50 35 22 16 14 ; 13 17 18 20 17 16 16 15 16 14 15 || continuous: 59 60 60 60 58 53 43 32 24 17 14 ; 12 13 13 19 15 15 15 15 15 15 15 |
| trit-f5 | lam/AA2 | 80 81 81 79 75 73 67 62 52 49 44 ; 43 45 51 54 67 74 79 82 84 82 82 || continuous: 59 61 63 65 64 62 57 52 47 43 38 ; 38 42 48 55 62 66 68 69 70 69 67 |
| latent | latent/AB | 92 91 89 88 85 80 73 61 50 39 29 ; 19 27 41 45 52 63 65 75 84 88 88 |
| latent | latent/AA2 | 92 91 91 90 88 83 77 69 62 55 48 ; 45 51 58 68 77 83 87 90 91 92 93 |
| float | float/AB | 93 93 91 89 85 78 68 56 43 33 26 ; 15 16 21 29 36 50 65 78 88 90 90 |
| float | float/AA2 | 93 93 91 89 84 76 66 55 47 40 36 ; 39 45 53 61 71 80 87 90 92 92 93 |

| kind | what | p | random-mask gain kept (%) | scaled-delta gain kept (%) |
|---|---|---|---|---|
| trit-f0 | partial_A | 0.25 | -176 | -303 |
| trit-f0 | partial_A | 0.5 | -90 | -75 |
| trit-f0 | partial_A | 0.75 | 17 | 45 |
| trit-f0 | partial_A | 0.9 | 80 | 53 |
| trit-f0 | partial_A | 1.0 | 100 | 53 |
| trit-f0 | consensus A∩A' |  | -109 |  |
| trit-f0-slow | partial_A | 0.25 | -188 | -272 |
| trit-f0-slow | partial_A | 0.5 | -51 | -112 |
| trit-f0-slow | partial_A | 0.75 | 20 | 25 |
| trit-f0-slow | partial_A | 0.9 | 76 | 45 |
| trit-f0-slow | partial_A | 1.0 | 100 | 45 |
| trit-f0-slow | consensus A∩A' |  | -77 |  |
| trit-f5 | partial_A | 0.25 | -130 | -305 |
| trit-f5 | partial_A | 0.5 | 12 | -95 |
| trit-f5 | partial_A | 0.75 | 66 | -11 |
| trit-f5 | partial_A | 0.9 | 94 | 25 |
| trit-f5 | partial_A | 1.0 | 100 | 38 |
| trit-f5 | consensus A∩A' |  | -86 |  |
| latent | partial_A | 0.25 | -90 | -36 |
| latent | partial_A | 0.5 | 31 | 64 |
| latent | partial_A | 0.75 | 86 | 88 |
| latent | partial_A | 0.9 | 95 | 99 |
| latent | partial_A | 1.0 | 100 | 100 |
| float | partial_A | 0.25 | -17 | -18 |
| float | partial_A | 0.5 | 57 | 72 |
| float | partial_A | 0.75 | 93 | 95 |
| float | partial_A | 0.9 | 98 | 99 |
| float | partial_A | 1.0 | 100 | 100 |

| kind | A vs B identity (L1/L2) | base vs base2 identity | sep. bases avg | sep. task | aligned avg | aligned task |
|---|---|---|---|---|---|---|
| trit-f0 | 0.16/0.11 | 0.00/0.02 | -117 / -24600001726 | -80 / -36300001941 | -120 / -21250001685 | -114 / -37650001829 |
| trit-f0-slow | 0.53/0.22 | 0.02/0.06 | -258 / -964 | -137 / -1237 | -160 / -949 | -138 / -1220 |
| trit-f5 | 1.00/0.86 | 0.00/0.00 | -267 / -409 | -4 / -661 | -86 / -363 | 4 / -634 |
| latent | 1.00/1.00 | 0.02/0.02 | -181 / -1003 | -54 / -1184 | -84 / -940 | -12 / -1134 |
| float | 1.00/1.00 | 0.03/0.04 | -112 / -495 | -28 / -722 | -30 / -575 | 4 / -672 |

| kind | path | re-probed acc at t = 0, .2, .5, .8, 1 |
|---|---|---|
| trit-f0 | lam/AB | p_x: 91 91 89 82 79; p_y: 75 77 83 87 88; cp_x: 91 91 89 81 76 |
| trit-f0 | lam/AA2 | p_x: 91 91 89 91 91; cp_x: 91 92 90 92 91 |
| trit-f0-slow | lam/AB | p_x: 90 91 87 78 77; p_y: 73 76 82 86 87; cp_x: 91 91 88 81 76 |
| trit-f0-slow | lam/AA2 | p_x: 90 90 89 90 90; cp_x: 91 91 89 90 90 |
| trit-f5 | lam/AB | p_x: 91 91 87 78 77; p_y: 74 76 81 83 83; cp_x: 87 87 86 79 74 |
| trit-f5 | lam/AA2 | p_x: 91 91 90 91 91; cp_x: 87 87 88 88 88 |
| latent | latent/AB | p_x: 92 91 89 82 79; p_y: 76 83 88 90 91 |
| latent | latent/AA2 | p_x: 92 92 91 92 93 |
| float | float/AB | p_x: 93 93 88 81 79; p_y: 74 81 89 91 92 |
| float | float/AA2 | p_x: 93 92 91 92 93 |

## extra_rp_fh (2 seeds)

| kind | fork steps | fork acc A / B | codes moved A / null | |dW|/|W| A | merge | gain kept A / B | re-probed A / B | A merged with null fork |
|---|---|---|---|---|---|---|---|---|
| trit-f0 | 150 | 89.3 / 86.9 | 35% / 36% | 0.85 | trit-space/avg | 43 / 8 | 94 / 93 | -16 |
| trit-f0 | 150 | 89.3 / 86.9 | 35% / 36% | 0.85 | trit-space/ties | -211 / -123 | 78 / 99 | -183 |
| trit-f0 | 150 | 89.3 / 86.9 | 35% / 36% | 0.85 | lamh/avg | 43 / 3 | 95 / 96 | -10 |
| trit-f0 | 150 | 89.3 / 86.9 | 35% / 36% | 0.85 | lamh/ties | -173 / -90 | 88 / 105 | -159 |
| trit-f0 | 500 | 88.8 / 89.9 | 50% / 49% | 1.16 | trit-space/avg | -42 / 15 | 90 / 89 | -38 |
| trit-f0 | 500 | 88.8 / 89.9 | 50% / 49% | 1.16 | trit-space/ties | -398 / -178 | 48 / 67 | -298 |
| trit-f0 | 500 | 88.8 / 89.9 | 50% / 49% | 1.16 | lamh/avg | -41 / 15 | 94 / 93 | -31 |
| trit-f0 | 500 | 88.8 / 89.9 | 50% / 49% | 1.16 | lamh/ties | -357 / -109 | 66 / 75 | -263 |
| trit-f0 | 1500 | 90.2 / 90.1 | 59% / 58% | 1.34 | trit-space/avg | -70 / -23 | 84 / 91 | -73 |
| trit-f0 | 1500 | 90.2 / 90.1 | 59% / 58% | 1.34 | trit-space/ties | -368 / -203 | 34 / 55 | -295 |
| trit-f0 | 1500 | 90.2 / 90.1 | 59% / 58% | 1.34 | lamh/avg | -76 / -15 | 89 / 91 | -82 |
| trit-f0 | 1500 | 90.2 / 90.1 | 59% / 58% | 1.34 | lamh/ties | -339 / -161 | 54 / 62 | -234 |
| trit-f0-slow | 150 | 87.5 / 86.2 | 17% / 16% | 0.53 | trit-space/avg | -1 / 4 | 77 / 87 | -13 |
| trit-f0-slow | 150 | 87.5 / 86.2 | 17% / 16% | 0.53 | trit-space/ties | -74 / -35 | 96 / 95 | -86 |
| trit-f0-slow | 150 | 87.5 / 86.2 | 17% / 16% | 0.53 | lamh/avg | 3 / 4 | 77 / 91 | -11 |
| trit-f0-slow | 150 | 87.5 / 86.2 | 17% / 16% | 0.53 | lamh/ties | -49 / -28 | 97 / 104 | -69 |
| trit-f0-slow | 500 | 89.1 / 88.5 | 34% / 35% | 0.85 | trit-space/avg | -16 / -9 | 89 / 83 | -30 |
| trit-f0-slow | 500 | 89.1 / 88.5 | 34% / 35% | 0.85 | trit-space/ties | -234 / -154 | 69 / 80 | -263 |
| trit-f0-slow | 500 | 89.1 / 88.5 | 34% / 35% | 0.85 | lamh/avg | -21 / -9 | 81 / 84 | -29 |
| trit-f0-slow | 500 | 89.1 / 88.5 | 34% / 35% | 0.85 | lamh/ties | -166 / -106 | 78 / 86 | -261 |
| trit-f0-slow | 1500 | 91.1 / 90.2 | 51% / 51% | 1.15 | trit-space/avg | -84 / -79 | 63 / 73 | -20 |
| trit-f0-slow | 1500 | 91.1 / 90.2 | 51% / 51% | 1.15 | trit-space/ties | -378 / -250 | 24 / 54 | -315 |
| trit-f0-slow | 1500 | 91.1 / 90.2 | 51% / 51% | 1.15 | lamh/avg | -80 / -75 | 64 / 73 | -28 |
| trit-f0-slow | 1500 | 91.1 / 90.2 | 51% / 51% | 1.15 | lamh/ties | -304 / -220 | 31 / 56 | -249 |
| trit-f5 | 150 | 91.1 / 90.7 | 9% / 4% | 0.39 | trit-space/avg | 62 / 75 | 85 / 87 | 61 |
| trit-f5 | 150 | 91.1 / 90.7 | 9% / 4% | 0.39 | trit-space/ties | 82 / 78 | 97 / 97 | 68 |
| trit-f5 | 150 | 91.1 / 90.7 | 9% / 4% | 0.39 | lamh/avg | 62 / 76 | 87 / 87 | 57 |
| trit-f5 | 150 | 91.1 / 90.7 | 9% / 4% | 0.39 | lamh/ties | 76 / 69 | 102 / 98 | 62 |
| trit-f5 | 500 | 92.0 / 90.9 | 15% / 8% | 0.56 | trit-space/avg | 58 / 67 | 85 / 98 | 59 |
| trit-f5 | 500 | 92.0 / 90.9 | 15% / 8% | 0.56 | trit-space/ties | 58 / 75 | 89 / 103 | 50 |
| trit-f5 | 500 | 92.0 / 90.9 | 15% / 8% | 0.56 | lamh/avg | 58 / 66 | 87 / 98 | 54 |
| trit-f5 | 500 | 92.0 / 90.9 | 15% / 8% | 0.56 | lamh/ties | 58 / 63 | 92 / 104 | 58 |
| trit-f5 | 1500 | 92.1 / 91.5 | 21% / 12% | 0.72 | trit-space/avg | 59 / 81 | 89 / 100 | 71 |
| trit-f5 | 1500 | 92.1 / 91.5 | 21% / 12% | 0.72 | trit-space/ties | 25 / 65 | 91 / 97 | 74 |
| trit-f5 | 1500 | 92.1 / 91.5 | 21% / 12% | 0.72 | lamh/avg | 58 / 80 | 91 / 98 | 73 |
| trit-f5 | 1500 | 92.1 / 91.5 | 21% / 12% | 0.72 | lamh/ties | 31 / 71 | 90 / 98 | 66 |
| latent | 150 | 90.5 / 90.0 | 12% / 8% | 0.43 | latent/avg | 71 / 62 | 77 / 81 | 61 |
| latent | 150 | 90.5 / 90.0 | 12% / 8% | 0.43 | latent/ties | 74 / 67 | 87 / 84 | 73 |
| latent | 500 | 91.5 / 91.7 | 19% / 10% | 0.55 | latent/avg | 62 / 64 | 85 / 87 | 59 |
| latent | 500 | 91.5 / 91.7 | 19% / 10% | 0.55 | latent/ties | 68 / 49 | 91 / 89 | 77 |
| latent | 1500 | 92.7 / 91.7 | 25% / 10% | 0.67 | latent/avg | 67 / 69 | 85 / 91 | 69 |
| latent | 1500 | 92.7 / 91.7 | 25% / 10% | 0.67 | latent/ties | 65 / 48 | 90 / 96 | 85 |
| float | 150 | 91.3 / 89.9 | 100% / 100% | 0.19 | float/avg | 84 / 79 | 89 / 93 | 84 |
| float | 150 | 91.3 / 89.9 | 100% / 100% | 0.19 | float/ties | 87 / 79 | 98 / 97 | 91 |
| float | 500 | 93.1 / 91.8 | 100% / 100% | 0.31 | float/avg | 81 / 82 | 89 / 92 | 83 |
| float | 500 | 93.1 / 91.8 | 100% / 100% | 0.31 | float/ties | 79 / 81 | 91 / 89 | 90 |
| float | 1500 | 93.5 / 92.4 | 100% / 100% | 0.40 | float/avg | 82 / 82 | 88 / 88 | 86 |
| float | 1500 | 93.5 / 92.4 | 100% / 100% | 0.40 | float/ties | 76 / 77 | 90 / 88 | 96 |

## lmc (2 seeds), frozen heads, accuracy at t = 0, 0.1, ..., 1

| kind | path | accuracy |
|---|---|---|
| trit-f0 | trit-space/AA2 | A: 90 90 90 89 89 88 86 86 91 91 91 |
| trit-f0 | trit-space/AB | A: 90 90 90 80 80 67 47 47 9 9 9; B: 13 13 13 54 54 68 76 76 90 90 90 |
| trit-f0 | lam-cont/AA2 | A: 76 78 79 81 83 83 83 82 82 81 79 |
| trit-f0 | lam-cont/AB | A: 76 77 77 78 77 72 60 36 20 13 11; B: 13 16 23 40 56 68 73 75 76 76 75 |
| trit-f0 | base body + frozen heads | A 76.4, B 72.5 |
| trit-f5 | trit-space/AA2 | A: 92 92 92 92 92 93 93 93 92 92 92 |
| trit-f5 | trit-space/AB | A: 92 92 92 90 90 87 75 75 38 38 38; B: 28 28 28 69 69 88 90 90 92 92 92 |
| trit-f5 | lam-cont/AA2 | A: 73 76 79 81 82 81 81 79 76 73 69 |
| trit-f5 | lam-cont/AB | A: 73 74 74 75 75 73 72 67 54 38 24; B: 19 32 47 60 65 66 67 66 66 65 65 |
| trit-f5 | base body + frozen heads | A 78.6, B 71.3 |
| latent | latent/AA2 | A: 93 93 92 92 93 92 92 92 93 93 93 |
| latent | latent/AB | A: 93 93 92 91 90 88 84 80 75 68 58; B: 28 44 58 69 79 86 89 90 91 91 92 |
| latent | base body + frozen heads | A 77.4, B 72.6 |
| float | float/AA2 | A: 93 94 94 94 94 94 94 94 93 93 94 |
| float | float/AB | A: 93 93 93 93 92 90 88 85 80 74 65; B: 54 66 75 82 87 89 90 91 92 92 92 |
| float | base body + frozen heads | A 75.2, B 73.2 |
