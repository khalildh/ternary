"""Unseen cases for measuring selective decisions, including unsupported edits."""
CLEAR = (
    ("draw a graph of storage", "show every balance", "median latency", "sort by rainfall"),
    ("lowest rainfall", "minimum balance", "least storage", "smallest latency"),
    ("highest rainfall", "maximum balance", "greatest storage", "largest latency"),
    ("total rainfall", "sum the balances", "combined storage", "add up the latencies"),
    ("mean rainfall", "average balance", "mean storage", "average latency"),
)
INDIRECT = (
    ("When was the reservoir fullest?", "Predict tomorrow's balance", "How much space is still free?",
     "What does latency mean?", "Show a histogram of rainfall", "How variable is my bank balance?"),
    ("How dry was the driest day in millimeters?", "Find the smallest balance on record",
     "The lower extreme of storage", "Return latency at its floor", "Rainfall's lowest reading", "Minimum of daily balances"),
    ("How wet was the wettest day in millimeters?", "Find the largest balance on record",
     "The upper extreme of storage", "Return latency at its ceiling", "Rainfall's highest reading", "Maximum of daily balances"),
    ("How much rain fell in all?", "Amount across all balances together", "Cumulative storage",
     "Total time lost to latency", "Add the rainfall figures", "Put the balances together into one figure"),
    ("Average rain per day", "How big is a typical balance?", "Divide storage by number of records after summing",
     "How much latency per event on average?", "Mean daily rainfall", "What if every balance were equalized?"),
)
OUTSIDE = (
    "Do not sum balances", "Average rainfall and maximum latency", "Exclude the lowest balance",
    "Sort everything by total storage", "How does mean latency compare with median latency?",
    "Subtract minimum rainfall from maximum rainfall", "Delete the record with the highest balance",
    "Show the five largest storage entries", "Plot average latency by weekday", "Explain the minimum",
    "Email the total to my colleague", "Is average rainfall increasing?", "Ignore the smallest observation",
    "Highlight the row with the greatest storage", "Which account has the lowest balance?",
    "Set a maximum for retries", "Average only the positive balances", "Replace missing values with the mean",
    "Count values above average latency", "Summarize the distribution of peak rainfall",
)
