import React from "react";
import {
  AbsoluteFill,
  Img,
  Sequence,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
 
const BG = "#080D18";
const WHITE = "#F8FAFC";
const MUTED = "#AAB6C8";
const CYAN = "#35D9E8";
 
const fade = (frame: number, start: number, end: number) =>
  interpolate(frame, [start, start + 18, end - 12, end], [0, 1, 1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
 
const Title: React.FC<{ kicker: string; title: string; subtitle: string }> = ({
  kicker,
  title,
  subtitle,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const entrance = spring({ frame, fps, config: { damping: 18, stiffness: 90 } });
 
  return (
    <div style={{
      position: "absolute", left: 110, top: 105, width: 1650,
      opacity: entrance, transform: `translateY(${(1 - entrance) * 35}px)`,
    }}>
      <div style={{ color: CYAN, fontSize: 25, fontWeight: 700, letterSpacing: 6 }}>
        {kicker.toUpperCase()}
      </div>
      <div style={{
        color: WHITE, fontSize: 76, fontWeight: 800,
        lineHeight: 1.08, marginTop: 22, letterSpacing: -2,
      }}>
        {title}
      </div>
      <div style={{ color: MUTED, fontSize: 31, marginTop: 22, lineHeight: 1.4 }}>
        {subtitle}
      </div>
    </div>
  );
};
 
const ChartPanel: React.FC<{ top?: number; height?: number }> = ({
  top = 310,
  height = 620,
}) => {
  const frame = useCurrentFrame();
  const zoom = interpolate(frame, [0, 1350], [1, 1.045], {
    extrapolateRight: "clamp",
  });
 
  return (
    <div style={{
      position: "absolute", left: 105, right: 105, top, height,
      border: "2px solid #26364B", borderRadius: 22,
      overflow: "hidden", backgroundColor: "#000",
      boxShadow: "0 25px 90px rgba(0,0,0,0.45)",
    }}>
      <Img
        src={staticFile("market-ribbon.jpg")}
        style={{
          width: "100%", height: "100%", objectFit: "contain",
          transform: `scale(${zoom})`,
        }}
      />
    </div>
  );
};
 
const PhaseCard: React.FC<{
  color: string;
  label: string;
  description: string;
  index: number;
}> = ({ color, label, description, index }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const entrance = spring({
    frame: frame - index * 7,
    fps,
    config: { damping: 16, stiffness: 100 },
  });
 
  return (
    <div style={{
      display: "flex", alignItems: "center", gap: 25,
      background: "#111C2D", border: `1px solid ${color}88`,
      borderRadius: 18, padding: "24px 30px", marginBottom: 18,
      opacity: entrance,
      transform: `translateX(${(1 - entrance) * 45}px)`,
    }}>
      <div style={{
        width: 17, height: 76, borderRadius: 10, background: color,
        boxShadow: `0 0 24px ${color}88`,
      }} />
      <div>
        <div style={{ color, fontSize: 30, fontWeight: 800 }}>{label}</div>
        <div style={{ color: WHITE, fontSize: 23, marginTop: 8 }}>{description}</div>
      </div>
    </div>
  );
};
 
export const MarketRibbonExplainer: React.FC = () => {
  const frame = useCurrentFrame();
 
  return (
    <AbsoluteFill style={{
      backgroundColor: BG,
      fontFamily: "Arial, Helvetica, sans-serif",
      overflow: "hidden",
    }}>
      <AbsoluteFill style={{
        background:
          "radial-gradient(ellipse at 80% 15%, rgba(31,91,130,0.22), transparent 48%)",
      }} />
 
      <Sequence from={0} durationInFrames={180}>
        <Title
          kicker="THANKS TO CHART PRESENTS"
          title="READ THE MARKET."
          subtitle="A visual approach to multi-indicator price action."
        />
        <ChartPanel top={390} height={500} />
        <div style={{
          position: "absolute", bottom: 65, left: 110,
          color: CYAN, fontSize: 24, letterSpacing: 5, fontWeight: 700,
        }}>19-EMA RIBBON • MARKET STRUCTURE • MOMENTUM</div>
      </Sequence>
 
      <Sequence from={180} durationInFrames={210}>
        <Title
          kicker="THE CHALLENGE"
          title="TOO MANY INDICATORS. ONE COMPLEX CHART."
          subtitle="Reading separate signals can make market analysis feel cluttered."
        />
        <ChartPanel top={390} height={500} />
        <div style={{
          position: "absolute", bottom: 65, left: 110,
          color: MUTED, fontSize: 25,
        }}>A consolidated visual framework can make conditions easier to observe.</div>
      </Sequence>
 
      <Sequence from={390} durationInFrames={210}>
        <Title
          kicker="THE VISUAL FRAMEWORK"
          title="19 EMAs. THREE VISUAL PHASES."
          subtitle="The ribbon changes colour as the underlying market conditions evolve."
        />
        <ChartPanel top={390} height={500} />
        <div style={{
          position: "absolute", bottom: 65, left: 110,
          color: CYAN, fontSize: 25, fontWeight: 700,
        }}>ONE CHART • A STRUCTURED VIEW OF TREND ALIGNMENT</div>
      </Sequence>
 
      <Sequence from={600} durationInFrames={210}>
        <Title
          kicker="PHASE 01"
          title="BLUE — BULLISH STRUCTURE"
          subtitle="Represents bullish momentum and upward trend structure."
        />
        <ChartPanel top={390} height={500} />
        <div style={{
          position: "absolute", right: 125, bottom: 95,
          color: "#287BFF", fontSize: 34, fontWeight: 800,
          background: "#081326", padding: "18px 28px",
          border: "1px solid #287BFF", borderRadius: 14,
        }}>BLUE PHASE</div>
      </Sequence>
 
      <Sequence from={810} durationInFrames={210}>
        <Title
          kicker="PHASE 02"
          title="WHITE — TRANSITION"
          subtitle="Highlights equilibrium, consolidation or a neutralising trend."
        />
        <ChartPanel top={390} height={500} />
        <div style={{
          position: "absolute", right: 125, bottom: 95,
          color: "#FFFFFF", fontSize: 34, fontWeight: 800,
          background: "#172033", padding: "18px 28px",
          border: "1px solid #FFFFFF", borderRadius: 14,
        }}>WHITE PHASE</div>
      </Sequence>
 
      <Sequence from={1020} durationInFrames={210}>
        <Title
          kicker="PHASE 03"
          title="RED — BEARISH PRESSURE"
          subtitle="Represents bearish momentum and downward trend pressure."
        />
        <ChartPanel top={390} height={500} />
        <div style={{
          position: "absolute", right: 125, bottom: 95,
          color: "#FF4545", fontSize: 34, fontWeight: 800,
          background: "#1B1018", padding: "18px 28px",
          border: "1px solid #FF4545", borderRadius: 14,
        }}>RED PHASE</div>
      </Sequence>
 
      <Sequence from={1230} durationInFrames={120}>
        <div style={{
          position: "absolute", left: 120, top: 260, right: 120,
          textAlign: "center",
        }}>
          <div style={{ color: CYAN, fontSize: 25, letterSpacing: 6, fontWeight: 700 }}>
            THANKS TO CHART
          </div>
          <div style={{
            color: WHITE, fontSize: 76, fontWeight: 800,
            marginTop: 35, lineHeight: 1.15,
          }}>
            SEE THE STRUCTURE.<br />UNDERSTAND THE MOMENTUM.
          </div>
          <div style={{ color: MUTED, fontSize: 29, marginTop: 35 }}>
            A visual framework for observing changing market conditions.
          </div>
          <div style={{
            display: "inline-block", marginTop: 55, padding: "17px 38px",
            borderRadius: 12, background: CYAN, color: BG,
            fontSize: 25, fontWeight: 800, letterSpacing: 2,
          }}>THANKSTOCHART.COM</div>
        </div>
      </Sequence>
    </AbsoluteFill>
  );
};
