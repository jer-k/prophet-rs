# prophet-holidays

Offline country calendars from Python Prophet 1.4.0 and holidays 0.104.
The snapshot covers 1995–2060 and has known gaps. For example, some countries
start after 1995, and India's Hindu holidays cover only 2001–2035.

Pass training timestamps in epoch milliseconds to
`prophet_holidays::country_holidays("US", &history)` to populate `Prophet::holidays`.
`prophet_holidays::supported_country_codes()` lists the codes and aliases.
