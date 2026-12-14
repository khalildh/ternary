"""Fixed request splits. Labels follow table_query. Zero means unsupported."""
TRAIN = (
    ("median cost", "plot the prices", "how many entries", "ignore shipping", "show every weight",
     "sort by distance", "where is my package", "delete the first order"),
    ("lowest cost", "what is the minimum price", "smallest weight", "least distance",
     "show the cheapest item", "which order costs least", "minimum shipping fee", "lowest weight please"),
    ("highest cost", "what is the maximum price", "largest weight", "greatest distance",
     "show the most expensive item", "which order costs most", "maximum shipping fee", "highest weight please"),
    ("total cost", "what is the sum of prices", "combined weight", "add up the distance",
     "sum all orders", "total shipping fee", "add the prices together", "combined cost please"),
    ("average cost", "what is the mean price", "average weight", "mean distance",
     "average over all orders", "mean shipping fee", "average the prices", "average cost please"),
)

DIRECT = (
    ("median margin", "plot the loads", "how many queries", "sort by counter payload bytes"),
    ("minimum margin", "lowest load", "smallest number of queries", "least counter payload bytes"),
    ("maximum margin", "highest load", "largest number of queries", "greatest counter payload bytes"),
    ("total margin", "sum of loads", "add up the queries", "combined counter payload bytes"),
    ("mean margin", "average load", "average number of queries", "mean counter payload bytes"),
)

TRANSFER = (
    ("give me the midpoint of the sorted margins", "draw a graph of load",
     "report the variance of queries", "list the byte sizes individually",
     "is there a trend in margin", "remove duplicates from load",
     "which experiment ran yesterday", "put the byte sizes in ascending order"),
    ("how low did the margin get", "find the bottom value for load",
     "fewest queries in any experiment", "the tiniest byte size recorded",
     "where did margin hit its floor", "lightest load observed",
     "queries at the lower extreme", "return the first byte size after sorting from low to high"),
    ("how high did the margin get", "find the peak value for load",
     "most queries in any experiment", "the biggest byte size recorded",
     "where did margin hit its ceiling", "heaviest load observed",
     "queries at the upper extreme", "return the last byte size after sorting from low to high"),
    ("accumulate every margin", "what do the loads amount to altogether",
     "queries across all experiments put together", "grand tally of byte sizes",
     "pool the margin values", "load after adding every row",
     "how many queries were made in all", "cumulative byte size"),
    ("what was the typical margin per experiment", "divide the accumulated load by the row count",
     "queries per run averaged across the series", "arithmetic center of the byte sizes",
     "if every run had equal margin what would it be", "load on a per trial basis",
     "balance out the queries evenly between experiments", "bytes per entry across the dataset"),
)

# Independent follow-ups for the correction experiment. The first set reuses
# one expression from each earlier pair with new fields. The second avoids it.
REUSE = (
    ("draw a graph of latency", "report the variance of sales", "list the costs individually", "remove duplicates from speed"),
    ("how low did the latency get", "find the bottom value for sales", "fewest trips in any week", "lightest parcel observed"),
    ("how high did the latency get", "find the peak value for sales", "most trips in any week", "heaviest parcel observed"),
    ("accumulate every cost", "what do the sales amount to altogether", "grand tally of sales", "cumulative trip duration"),
    ("what was the typical latency per run", "divide the accumulated sales by the row count",
     "arithmetic center of the costs", "speed on a per trip basis"),
)
NOVEL = (
    ("visualize the distribution of times", "name the busiest store",
     "return three sampled rows", "is the parcel usually late"),
    ("give the lower bound of observed latency", "worst sales day by revenue, expressed as an amount",
     "shortest trip duration", "how small a parcel was shipped by weight"),
    ("give the upper bound of observed latency", "best sales day by revenue, expressed as an amount",
     "longest trip duration", "how large a parcel was shipped by weight"),
    ("roll up every latency into one figure", "sales added across stores",
     "end to end time when all trips are consecutive", "how much would the entire shipment weigh"),
    ("per observation latency if the aggregate were spread equally", "sales divided by stores",
     "typical duration of a single trip", "parcel weight if redistributed equally among parcels"),
)
