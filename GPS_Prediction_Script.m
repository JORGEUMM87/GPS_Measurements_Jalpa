clc; clear all; close all;

%% Load GPS data
load('DATOSGPS_L.mat')

% Example selection of data segment
% DATOSGPS_L indices: 102:247, 273:391 
P_GPS = DATOSGPS_L(102:247,:);

% Swap columns: (assuming col3 = altitude, col4 = velocity)
A = P_GPS(:,3);
P_GPS(:,3) = P_GPS(:,4);
P_GPS(:,4) = A;

%% Define coordinate limits for map visualization
minLong = min(P_GPS(:,1)) - 0.0001;
maxLong = max(P_GPS(:,1)) + 0.00001;
minLat  = max(P_GPS(:,2)) - 0.001;
maxLat  = max(P_GPS(:,2)) + 0.00001;

%% Plot map using M_Map toolbox
m_proj('oblique mercator', 'longitudes',[minLat maxLat], ...
    'latitudes',[maxLong minLong], 'direction','vertical','aspect',1);
m_coast;
m_grid;

%% Convert Lat/Long to Cartesian coordinates (X,Y)
[X,Y] = m_ll2xy(P_GPS(:,2), P_GPS(:,1));

figure(1); hold on;
line(X,Y); % Trajectory in projected coordinates

figure;
plot(X.*100, Y.*100);
xlabel('X'); ylabel('Y');
title('Conversion from Lat/Long to Cartesian coordinates');
grid on;

%% Velocity visualization (converted to km/h)
figure;
plot3(X, Y, P_GPS(:,3).*3.6);
grid on;
xlabel('X'); ylabel('Y'); zlabel('Velocity (km/h)');
title('3D trajectory with velocity');

figure;
plot(P_GPS(:,3).*3.6);
ylabel('Velocity (km/h)');
xlabel('Samples');

%% Convert back to geographic coordinates
[LONG, LAT] = m_xy2ll(X,Y);

%% Distance estimation between two selected points
lon1 = LONG(83); lat1 = LAT(83);
lon2 = LONG(102); lat2 = LAT(102);
[distance, a12, a21] = m_idist(lon1, lat1, lon2, lat2);

%% Spline interpolation to densify trajectory
Z = P_GPS(:,3);
[Xx1, Yy1, Zz1] = splinevector(X, Y, Z, length(X)*2);

% Add Gaussian noise to simulate measurement uncertainty
XXm = Xx1;
YYm = Yy1;
ZZm = Zz1;

A1 = 0.01;
XXm = XXm + (randn(length(XXm),1) * (A1*std(X)))';
YYm = YYm + (randn(length(YYm),1) * (A1*std(Y)))';
ZZm = ZZm + (randn(length(ZZm),1) * (A1*std(Z)))';

figure(8); hold on;
plot3(Xx1*100, Yy1*100, ones(numel(Xx1),1)*1, 'o');

figure(7); hold on;
plot3(Xx1*100, Yy1*100, Zz1.*3.6, 'o');

%% Kalman Filter Parameters
dT = 0.5;
accelnoise = 0.75; % acceleration noise (m/s^2)

%% ---------- Kalman Filter Implementation ----------
delT = 0.5;
Nsamples = length(XXm);
t = 0:delT:delT*(Nsamples-1);

sigma_model = 2;
sigma_meas  = 15/4;

% Initial state: position + velocity
x = [XXm(1); 0];

A = [1 delT; 0 1]; % state transition matrix
C = [1 0];         % observation matrix

% Process noise covariance
Q = sigma_model^2 * [(delT^2)/2 (delT)/2;
                     (delT)/2 1];

% Measurement noise covariance
R = sigma_meas^2;

P = Q; % initial covariance
y = XXm;

hat_x = [];

for i = 1:length(y)
    [xpred, Ppred] = predict(x, P, A, Q);
    [nu, S] = innovation(xpred, Ppred, y(i), C, R);
    [x, P, K] = innovation_update(xpred, Ppred, nu, S, C);
    hat_x = [hat_x x];
end

poshatx = hat_x';

% Mean Squared Error (Kalman vs interpolated reference)
MSE_KALMAN_POS_REF = mse(poshatx(:,1), Xx1')

%% Repeat for Y coordinate
y1 = YYm;
x = [y1(1); 0];
hat_y = [];

for i = 1:length(y1)
    [xpred, Ppred] = predict(x, P, A, Q);
    [nu, S] = innovation(xpred, Ppred, y1(i), C, R);
    [x, P, K] = innovation_update(xpred, Ppred, nu, S, C);
    hat_y = [hat_y x];
end

poshaty = hat_y';

%% Plot Kalman results
figure;
plot(t, y, 'b'); hold on;
plot(t, hat_x(1,:), 'g');
title('Position estimation results');
xlabel('Time (s)');
ylabel('Position (m)');
legend('Measurements','Kalman estimate');

%% ---------- I-UFIR Filter ----------
Tau = 0.5;
A = [1 Tau (Tau^2)/2; 0 1 Tau; 0 0 1];
C = [1 0 0];
K = 3;

% Optimal horizon length
N_opt1 = round(sqrt((12*sigma_meas)/(dT^2*accelnoise)));
p_opt = 1;

hat_xu = Ufir_Iter_Smooth_filter(XXm, A, C, K, N_opt1, -p_opt);
hat_yu = Ufir_Iter_Smooth_filter(YYm, A, C, K, N_opt1, -p_opt);
hat_zu = Ufir_Iter_Smooth_filter(ZZm, A, C, K, N_opt1, -p_opt);

%% ---------- UMAF Filter ----------
N = N_opt1;

% FIR filtering for X
for ji = 0:(length(XXm)-1)
    if ji >= (N-1)
        aux1 = 0;
        for u = 0:(N-1)
            aux1 = aux1 + (((2*((2*N)-1)-(6*u))/(N*(N+1))) * XXm(ji-u+1));
        end
        LOMA_X(ji+1) = aux1;
    else
        LOMA_X(ji+1) = 0;
    end
end

% FIR filtering for Y
for ji = 0:(length(YYm)-1)
    if ji >= (N-1)
        aux1 = 0;
        for u = 0:(N-1)
            aux1 = aux1 + (((2*((2*N)-1)-(6*u))/(N*(N+1))) * YYm(ji-u+1));
        end
        LOMA_Y(ji+1) = aux1;
    else
        LOMA_Y(ji+1) = 0;
    end
end

%% ---------- MSE Comparison ----------
MSE_KALMAN_POS_MEA_X = mse(poshatx(:,1), XXm');
MSE_IUFIR_POS_MEA_X  = mse(hat_xu(1,2:end), XXm);
MSE_FIRF_POS_MEA_X   = mse(LOMA_X, XXm');

MSE_KALMAN_POS_MEA_Y = mse(poshaty(:,1), YYm');
MSE_IUFIR_POS_MEA_Y  = mse(hat_yu(1,2:end), YYm);
MSE_FIRF_POS_MEA_Y   = mse(LOMA_Y, YYm');

%% Convert filtered results back to Lat/Long
[LonNoise, LatNoise] = m_xy2ll(XXm, YYm);
[LonKF, LatKF]       = m_xy2ll(poshatx(:,1), poshaty(:,1));
[LonIUFIR, LatIUFIR] = m_xy2ll(hat_xu(1,:)', hat_yu(1,:)');
[LonUMAF, LatUMAF]   = m_xy2ll(LOMA_X, LOMA_Y);

%% Geographic visualization
figure;
subplot(1,3,1);
geoplot(LatNoise, LonNoise, '.'); hold on;
geoplot(LatKF, LonKF, '-r');
title('Kalman Filter');

subplot(1,3,2);
geoplot(LatNoise, LonNoise, '.'); hold on;
geoplot(LatIUFIR(15:end), LonIUFIR(15:end), '-r');
title('I-UFIR Filter');

subplot(1,3,3);
geoplot(LatNoise, LonNoise, '.'); hold on;
geoplot(LatUMAF(15:end), LonUMAF(15:end), '-r');
title('UMAF Filter');

%% Final comparison plots
figure;
plot(t, XXm, '.b'); hold on;
plot(t, hat_xu(1,:), '-k');
plot(t, poshatx(:,1), '--g');
plot(t, LOMA_X, '--r');
legend('GPS','I-UFIR','Kalman','UFIR');
title('X coordinate comparison');

figure;
plot(XXm, YYm, '.b'); hold on;
plot(hat_xu(1,:), hat_yu(1,:), '-k');
plot(poshatx(:,1), poshaty(:,1), '--g');
plot(LOMA_X, LOMA_Y, '--r');
legend('GPS','I-UFIR','Kalman','UFIR');
title('Trajectory comparison');
