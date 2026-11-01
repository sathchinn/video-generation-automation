import React from "react";
import {
  AbsoluteFill,
  CalculateMetadataFunction,
  Img,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

/**
 * PrintSlideshow — square slideshow of finished still artwork.
 *
 * Built for print-shop listing videos (Etsy allows 5-15s, played silently),
 * where the whole artwork must stay visible. Unlike the stock renderers this
 * one contains the image rather than covering the frame, and takes its
 * dimensions from useVideoConfig so it works at any registered size.
 */

export interface PrintSlideshowCut {
  id?: string;
  source: string;
  in_seconds: number;
  out_seconds: number;
  transition_duration?: number;
}

export interface PrintSlideshowProps {
  cuts: PrintSlideshowCut[];
  backgroundColor?: string;
}

const DEFAULT_FADE = 0.4;

const Slide: React.FC<{ cut: PrintSlideshowCut; fps: number }> = ({ cut, fps }) => {
  const frame = useCurrentFrame();
  const fade = (cut.transition_duration ?? DEFAULT_FADE) * fps;
  const total = (cut.out_seconds - cut.in_seconds) * fps;

  const opacity = interpolate(
    frame,
    [0, fade, total - fade, total],
    [0, 1, 1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
  );
  // A slow drift keeps a still frame from reading as a frozen JPEG.
  const scale = interpolate(frame, [0, total], [1, 1.035], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <AbsoluteFill style={{ opacity, justifyContent: "center", alignItems: "center" }}>
      <Img
        src={cut.source.startsWith("http") ? cut.source : staticFile(cut.source)}
        style={{
          width: "100%",
          height: "100%",
          objectFit: "contain",
          transform: `scale(${scale})`,
        }}
      />
    </AbsoluteFill>
  );
};

export const PrintSlideshow: React.FC<PrintSlideshowProps> = ({
  cuts = [],
  backgroundColor = "#F3EDE2",
}) => {
  const { fps } = useVideoConfig();

  return (
    <AbsoluteFill style={{ backgroundColor }}>
      {cuts.map((cut, index) => (
        <Sequence
          key={cut.id ?? index}
          from={Math.round(cut.in_seconds * fps)}
          durationInFrames={Math.round((cut.out_seconds - cut.in_seconds) * fps)}
        >
          <Slide cut={cut} fps={fps} />
        </Sequence>
      ))}
    </AbsoluteFill>
  );
};

export const calculatePrintSlideshowMetadata: CalculateMetadataFunction<
  PrintSlideshowProps
> = async ({ props }) => {
  const cuts = props.cuts || [];
  if (cuts.length === 0) {
    return { durationInFrames: 30 * 10 };
  }
  const lastEnd = Math.max(...cuts.map((c) => c.out_seconds || 0));
  return { durationInFrames: Math.ceil(lastEnd * 30) };
};
