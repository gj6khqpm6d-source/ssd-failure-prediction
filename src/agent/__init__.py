"""Report agent foundation. The agent may only ADD a message or a chart to the existing daily report.

context.py  the data of one day, cut at that day (time lock), and the scan of every signal
tools.py    read-only lookups; every result gets an evidence id
views.py    draws a chart from a description; the description never contains data points
additions.py  checks proposed additions, inserts numbers, renders, and hands them to the report
No module here calls a model. The loop that does will use only these functions.
"""
