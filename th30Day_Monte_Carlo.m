%% 1. Read Table Using Your Exact Import Options
filename = 'KMI_5Y_1DAY_FROM_PERPLEXITY.csv';
opts = detectImportOptions(filename);

% Ensure the variable is imported as datetime
opts = setvartype(opts, 'date', 'datetime');

% Set datetime parsing options
opts = setvaropts(opts, 'date', ...
    'InputFormat', "uuuu-MM-dd'T'HH:mm:ssXXX", ...
    'TimeZone', '-05:00');

stockData = readtable(filename, opts);

% Fallback datetime check (from your script)
if ~isdatetime(stockData.date)
    stockData.date = datetime(stockData.date, InputFormat="uuuu-MM-dd'T'HH:mm:ssXXX", TimeZone="-05:00");
end

% Sort chronologically (oldest to newest) since CSV starts at 2026-10-09
stockData = sortrows(stockData, 'date', 'ascend');

%% 2. Split Training Data (Through June 30, 2026) & Actual July 2026 Data
cutoffDate = datetime("2026-06-30", "InputFormat", "yyyy-MM-dd", "TimeZone", "-05:00");
trainMask  = stockData.date <= cutoffDate;
julyMask   = (year(stockData.date) == 2026) & (month(stockData.date) == 7);

trainData  = stockData(trainMask, :);
julyData   = stockData(julyMask, :);

dates  = trainData.date;
closes = trainData.close;

%% 3. Calibrate GBM Parameters (Daily Time Step)
dailyReturns = diff(log(closes));
sigma = std(dailyReturns);    % Daily volatility
mu    = mean(dailyReturns);   % Daily drift

dt     = 1;                   % 1 trading day per step (since mu & sigma are daily)
nSteps = height(julyData);    % 22 trading days in July 2026
S0     = closes(end);         % June 30, 2026 close ($103.96)
nSim   = 10000;

%% 4. Vectorized Monte Carlo Simulation (nSim x nSteps+1)
rng(42); % Reproducibility
dW = sqrt(dt) * randn(nSim, nSteps);
dX = (mu - 0.5*sigma^2) * dt + sigma * dW;

logPaths    = [zeros(nSim, 1), cumsum(dX, 2)]; % Column 1 is Day 0 (June 30)
priceMatrix = S0 * exp(logPaths);              % nSim x 23

% Combine June 30 anchor date with the 22 July trading dates
simDates     = [dates(end); julyData.date];
actualPrices = [S0; julyData.close];

%% 5. Export Daily Summary Table
meanPricesEveryDay = mean(priceMatrix, 1)';
p05PricesEveryDay  = prctile(priceMatrix, 5, 1)';
p50PricesEveryDay  = prctile(priceMatrix, 50, 1)';
p95PricesEveryDay  = prctile(priceMatrix, 95, 1)';
maxPricesEveryDay  = max(priceMatrix, [], 1)';
minPricesEveryDay  = min(priceMatrix, [], 1)';

dailySimulationSummary = table(simDates, meanPricesEveryDay, p05PricesEveryDay, ...
    p50PricesEveryDay, p95PricesEveryDay, maxPricesEveryDay, minPricesEveryDay, ...
    'VariableNames', {'Date', 'MeanPrice', 'P05_Lower90', 'MedianPrice', 'P95_Upper90', 'MaxPrice', 'MinPrice'});
writetable(dailySimulationSummary, 'KMI_July2026_MonteCarlo_Summary.csv');

%% 6. Generate 4-Panel Diagnostic & Forecast Plots
nPlot = min(200, nSim);
idx   = randperm(nSim, nPlot);

figure('Name', 'KMI July 2026 Monte Carlo Analysis', 'Position', [100, 100, 1200, 800]);

% Subplot 1: Spaghetti Plot (Subset of Paths vs. Actual July)
subplot(2, 2, 1);
plot(simDates, priceMatrix(idx, :)', 'Color', [0.75 0.75 0.75], 'HandleVisibility', 'off'); hold on;
plot(simDates, meanPricesEveryDay, 'b--', 'LineWidth', 2, 'DisplayName', 'Simulated Mean');
plot(simDates, actualPrices, 'r-o', 'LineWidth', 2, 'MarkerSize', 4, 'DisplayName', 'Actual July 2026');
hold off; grid on;
title('Monte Carlo Paths (200 Subset) vs. Actual');
ylabel('KMI Price ($)');
legend('Location', 'northwest');

% Subplot 2: Confidence Interval Fan Chart (50% and 90% Cones)
subplot(2, 2, 2);
p25 = prctile(priceMatrix, 25, 1)';
p75 = prctile(priceMatrix, 75, 1)';
fill([simDates; flipud(simDates)], [p05PricesEveryDay; flipud(p95PricesEveryDay)], ...
    [0.85 0.90 0.98], 'EdgeColor', 'none', 'DisplayName', '90% CI (5th-95th)'); hold on;
fill([simDates; flipud(simDates)], [p25; flipud(p75)], ...
    [0.65 0.78 0.95], 'EdgeColor', 'none', 'DisplayName', '50% CI (25th-75th)');
plot(simDates, p50PricesEveryDay, 'b-', 'LineWidth', 2, 'DisplayName', 'Median Forecast');
plot(simDates, actualPrices, 'r-o', 'LineWidth', 2, 'MarkerSize', 4, 'DisplayName', 'Actual July 2026');
hold off; grid on;
title('July 2026 Confidence Interval Fan Chart');
ylabel('KMI Price ($)');
legend('Location', 'northwest');

% Subplot 3: Terminal Price Distribution (July 31, 2026)
subplot(2, 2, 3);
finalPrices = priceMatrix(:, end);
histogram(finalPrices, 50, 'Normalization', 'pdf', 'FaceColor', [0.2 0.5 0.8], 'EdgeColor', 'w'); hold on;
xline(actualPrices(end), 'r-', 'LineWidth', 2.5, 'Label', sprintf('Actual: $%.2f', actualPrices(end)));
xline(p05PricesEveryDay(end), 'k--', 'LineWidth', 1.5, 'Label', sprintf('5th Pct: $%.2f', p05PricesEveryDay(end)));
xline(p95PricesEveryDay(end), 'k--', 'LineWidth', 1.5, 'Label', sprintf('95th Pct: $%.2f', p95PricesEveryDay(end)));
hold off; grid on;
title('Simulated Closing Price Distribution (July 31)');
xlabel('KMI Price ($)');
ylabel('Probability Density');

% Subplot 4: Historical Context & Event Markers + July Forecast
subplot(2, 2, 4);
plot(dates, closes, 'b-', 'LineWidth', 1.5, 'DisplayName', 'Historical KMI'); hold on;
plot(simDates, priceMatrix(idx, :)', 'Color', [0.75 0.75 0.75], 'HandleVisibility', 'off');
plot(simDates, actualPrices, 'r-', 'LineWidth', 2, 'DisplayName', 'Actual July 2026');
xline(datetime("2022-03-08", "InputFormat", "yyyy-MM-dd", "TimeZone", "-05:00"), '--k', 'U.S. Bans Russian Oil', 'LabelVerticalAlignment', 'top');
xline(datetime("2026-02-28", "InputFormat", "yyyy-MM-dd", "TimeZone", "-05:00"), '--k', 'Strait of Hormuz Crisis', 'LabelVerticalAlignment', 'top');
hold off; grid on;
title('Full Historical Context & July Simulation');
ylabel('KMI Price ($)');
legend('Location', 'northwest');

sgtitle(' Kinder Morgan (KMI) July 2026 Monte Carlo Analysis');

%% 7. Summary Statistics
disp(['Starting Price (June 30, 2026): $', num2str(S0, '%.2f')]);
disp(['Actual July 31, 2026 Close:     $', num2str(actualPrices(end), '%.2f')]);
disp(['Mean simulated July 31 price:   $', num2str(mean(finalPrices), '%.2f')]);
disp(['P(July 31 price > S0):          ', num2str(mean(finalPrices > S0)*100, '%.2f'), '%']);
disp(['P(July 31 price > Actual):      ', num2str(mean(finalPrices > actualPrices(end))*100, '%.2f'), '%']);
