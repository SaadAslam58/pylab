%% Mountain Peak Optimization (Multivariable Calculus)
% Climb the mountain f(x, y) = 20 - (x^2 + y^2) using gradient ascent.
% Change the inputs below and press Run.

clc; clear; close all;

%% 1) Inputs
x     = -3;     % start x position (x0)
y     = -3;     % start y position (y0)
alpha = 0.1;    % learning rate
steps = 15;     % number of steps (epochs)

%% 2) The function
f = @(x, y) 20 - (x.^2 + y.^2);

%% 3) First partial derivatives (the gradient)
%    df/dx = -2x      df/dy = -2y
fx = @(x, y) -2*x;
fy = @(x, y) -2*y;

%% 4) Second partial derivatives (differentiate again)
%    d2f/dx2 = -2     d2f/dy2 = -2     d2f/dxdy = 0
fxx = -2;
fyy = -2;
fxy = 0;

% Second derivative test at the critical point (0, 0), where fx = fy = 0
D = fxx*fyy - fxy^2;
fprintf('Second derivatives: fxx = %d, fyy = %d, fxy = %d\n', fxx, fyy, fxy);
fprintf('D = fxx*fyy - fxy^2 = %d\n', D);
if D > 0 && fxx < 0
    fprintf('D > 0 and fxx < 0  ->  (0, 0) is a MAXIMUM (peak), z = %g\n\n', f(0, 0));
elseif D > 0
    fprintf('D > 0 and fxx > 0  ->  (0, 0) is a minimum\n\n');
elseif D < 0
    fprintf('D < 0  ->  (0, 0) is a saddle point\n\n');
else
    fprintf('D = 0  ->  test is inconclusive\n\n');
end

%% 5) Gradient ascent:  x_new = x + alpha * fx,   y_new = y + alpha * fy
path = zeros(steps + 1, 3);
path(1, :) = [x, y, f(x, y)];

fprintf('Step        x          y          z\n');
fprintf('%4d  %9.3f  %9.3f  %9.3f\n', 0, path(1, :));
for k = 1:steps
    x_new = x + alpha * fx(x, y);
    y_new = y + alpha * fy(x, y);
    x = x_new;
    y = y_new;
    path(k + 1, :) = [x, y, f(x, y)];
    fprintf('%4d  %9.3f  %9.3f  %9.3f\n', k, path(k + 1, :));
end
fprintf('\nFinal position: (%.3f, %.3f)   Height z = %.3f\n', x, y, f(x, y));

%% 6) Plot the mountain and the path
r = max(4, max(abs(path(:, 1:2)), [], 'all') * 1.1);   % make the surface big enough for the path
[X, Y] = meshgrid(linspace(-r, r, 40));
Z = f(X, Y);

fig = figure;
try theme(fig, 'light'); catch, end   % keeps the plot readable in dark mode (newer MATLAB)
surf(X, Y, Z, 'EdgeColor', 'none', 'FaceAlpha', 0.7);
hold on;
plot3(path(:, 1), path(:, 2), path(:, 3), 'r-o', 'LineWidth', 2, 'MarkerFaceColor', 'r');
hold off;
xlabel('X'); ylabel('Y'); zlabel('Elevation (z)');
title('Multivariable Gradient Ascent Path');
legend('Mountain Terrain', 'Calculated Path', 'Location', 'northwest');
grid on;
view(-45, 30);
